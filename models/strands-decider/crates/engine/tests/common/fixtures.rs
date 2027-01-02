//! Request builders, synthetic head datasets, and head-bundle security fixtures.

#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path};

use safetensors::{Dtype, tensor::TensorView};
use serde_json::json;
use tensa_strands_decider::{
    DecideRequest, DecideResponse, DecisionAnswer, HeadArch, HeadExample, HeadTarget,
    HeadTrainConfig, HeadWeights, OrderedMap, QuestionKind, QuestionSpec, TrainedHead,
    prompt::RenderedQuestion,
};

use super::{TestResult, f32_le_bytes};

pub fn decide_req(
    state: serde_json::Value,
    questions: OrderedMap<QuestionSpec>,
    images: Vec<String>,
) -> DecideRequest {
    DecideRequest {
        state,
        questions,
        model: None,
        images,
    }
}

pub fn ordered_questions(items: Vec<(&str, QuestionSpec)>) -> OrderedMap<QuestionSpec> {
    let mut qs = OrderedMap::new();
    for (k, v) in items {
        qs.push(k, v);
    }
    qs
}

pub fn choice_spec(instr: &str, opts: &[(&str, Option<&str>)]) -> QuestionSpec {
    QuestionSpec::choice(
        instr,
        opts.iter()
            .map(|(k, d)| ((*k).to_owned(), d.map(str::to_owned))),
    )
}

pub fn score_spec(instr: &str, levels: &[&str]) -> QuestionSpec {
    QuestionSpec::score(instr, levels.iter().map(|s| (*s).to_owned()).collect())
}

pub fn multi_question_request(state: &str) -> DecideRequest {
    decide_req(
        json!(state),
        ordered_questions(vec![
            ("urgent", QuestionSpec::noul("urgent refund")),
            (
                "queue",
                choice_spec(
                    "billing queue",
                    &[("alpha", None), ("beta", None), ("gamma", None)],
                ),
            ),
            ("severity", score_spec("severity", &["low", "high"])),
        ]),
        Vec::new(),
    )
}

pub fn single_choice_request(state: &str) -> DecideRequest {
    decide_req(
        json!(state),
        ordered_questions(vec![(
            "queue",
            choice_spec(
                "billing queue",
                &[("alpha", None), ("beta", None), ("gamma", None)],
            ),
        )]),
        Vec::new(),
    )
}

pub fn rendered_noul(name: &str, d_false: &str, d_true: &str) -> RenderedQuestion {
    RenderedQuestion {
        name: name.into(),
        kind: QuestionKind::Noul,
        question_ids: vec![],
        codes: vec!["A", "B"],
        options: vec!["false".into(), "true".into()],
        descriptions: vec![d_false.into(), d_true.into()],
    }
}

pub fn rendered_choice(
    name: &str,
    codes: Vec<&'static str>,
    options: &[&str],
    descriptions: &[&str],
) -> RenderedQuestion {
    RenderedQuestion {
        name: name.into(),
        kind: QuestionKind::Choice,
        question_ids: vec![],
        codes,
        options: options.iter().map(|s| (*s).to_owned()).collect(),
        descriptions: descriptions.iter().map(|s| (*s).to_owned()).collect(),
    }
}

pub fn extract_answer_probs(ans: &DecisionAnswer) -> Vec<f64> {
    match ans {
        DecisionAnswer::Choice { probabilities, .. }
        | DecisionAnswer::Score { probabilities, .. } => {
            probabilities.iter().map(|(_, p)| *p).collect()
        }
        DecisionAnswer::Noul { noul } => vec![1.0 - noul, *noul],
    }
}

pub fn response_probs(resp: &DecideResponse) -> Vec<Vec<f64>> {
    resp.answers
        .iter()
        .map(|(_, a)| extract_answer_probs(a))
        .collect()
}

/// Linearly separable synthetic dataset for Choice / Score head training.
pub fn separable_examples(
    n_per_class: usize,
    hidden_dim: usize,
    num_classes: usize,
    base_logit: f32,
    adversarial_logits: bool,
) -> Vec<HeadExample> {
    let mut out = Vec::with_capacity(n_per_class * num_classes);
    let stride = hidden_dim / num_classes;
    for c in 0..num_classes {
        for sample in 0..n_per_class {
            let hidden = (0..hidden_dim)
                .map(|d| {
                    let jitter = (((c * 29 + sample * 13 + d * 11) % 17) as f32 - 8.0) * 0.03;
                    (if d / stride == c { 2.5 } else { -0.75 }) + jitter
                })
                .collect();
            let mut capped_logits = vec![base_logit; num_classes];
            if adversarial_logits {
                capped_logits[(c + 1) % num_classes] = 4.0;
                capped_logits[c] = -3.0;
            }
            out.push(HeadExample {
                hidden,
                capped_logits,
                target: HeadTarget::Class(c),
            });
        }
    }
    out
}

pub fn head_train_cfg(
    kind: QuestionKind,
    options: &[&str],
    base_temp: f32,
    candidates: Vec<HeadArch>,
    max_epochs: usize,
) -> HeadTrainConfig {
    let mut cfg = HeadTrainConfig::default_for(
        kind,
        options.iter().map(|s| (*s).to_owned()).collect(),
        base_temp,
    );
    cfg.candidates = candidates;
    cfg.lrs = vec![1e-2];
    cfg.max_epochs = max_epochs;
    cfg
}

pub fn sample_linear_head(d: usize, k: usize) -> TrainedHead {
    TrainedHead {
        name: "route".to_owned(),
        kind: QuestionKind::Choice,
        options: (0..k).map(|i| format!("opt_{i}")).collect(),
        hidden_size: d,
        base_temperature: 1.5,
        temperature: 1.1,
        arch: HeadArch::LinearResidual,
        prompt_sha256: Some("sha256-prompt-v1".to_owned()),
        weights: HeadWeights::Linear {
            alpha: 0.9,
            norm_weight: vec![1.0; d],
            norm_bias: vec![0.0; d],
            weight: vec![0.05; k * d],
            bias: vec![0.01; k],
        },
    }
}

pub fn write_custom_bundle(
    dir: &Path,
    manifest_override: serde_json::Value,
    st_bytes: &[u8],
    weights_filename: &str,
) -> TestResult {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join(weights_filename), st_bytes)?;
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest_override)?,
    )?;
    Ok(())
}

pub fn serialize_linear_st(
    alpha: f32,
    norm_w: &[f32],
    norm_b: &[f32],
    w: &[f32],
    b: &[f32],
    k: usize,
    d: usize,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let (ab, nwb, nbb, wb, bb) = (
        f32_le_bytes(&[alpha]),
        f32_le_bytes(norm_w),
        f32_le_bytes(norm_b),
        f32_le_bytes(w),
        f32_le_bytes(b),
    );
    let views = BTreeMap::from([
        (
            "alpha".to_owned(),
            TensorView::new(Dtype::F32, vec![1], &ab)?,
        ),
        (
            "norm.weight".to_owned(),
            TensorView::new(Dtype::F32, vec![d], &nwb)?,
        ),
        (
            "norm.bias".to_owned(),
            TensorView::new(Dtype::F32, vec![d], &nbb)?,
        ),
        (
            "weight".to_owned(),
            TensorView::new(Dtype::F32, vec![k, d], &wb)?,
        ),
        (
            "bias".to_owned(),
            TensorView::new(Dtype::F32, vec![k], &bb)?,
        ),
    ]);
    Ok(safetensors::serialize(&views, None)?)
}

pub fn valid_manifest_for(
    st_bytes: &[u8],
    weights_file: &str,
    d: usize,
    k: usize,
) -> serde_json::Value {
    json!({
        "schema": "tensa.head/1", "name": "route", "kind": "choice",
        "options": (0..k).map(|i| format!("opt_{i}")).collect::<Vec<_>>(),
        "hiddenSize": d, "baseTemperature": 1.5, "temperature": 1.0,
        "arch": { "kind": "linearResidual" }, "promptSha256": "sha256-prompt-v1",
        "weightsFile": weights_file,
        "weightsBlake3": blake3::hash(st_bytes).to_hex().to_string(),
    })
}

/// Serializes linear head safetensors + valid BLAKE3 manifest into `dir`.
pub fn write_linear_bundle(
    dir: &Path,
    alpha: f32,
    w: &[f32],
    b: &[f32],
    st_k: usize,
    manifest_k: usize,
    d: usize,
) -> TestResult {
    let st = serialize_linear_st(alpha, &vec![1.0; d], &vec![0.0; d], w, b, st_k, d)?;
    write_custom_bundle(
        dir,
        valid_manifest_for(&st, "head.safetensors", d, manifest_k),
        &st,
        "head.safetensors",
    )
}

pub fn save_bundle_and_read_manifest(
    head: &TrainedHead,
    dir: &Path,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    head.save_bundle(dir)?;
    Ok(serde_json::from_str(&std::fs::read_to_string(
        dir.join("manifest.json"),
    )?)?)
}

pub fn write_mutated_manifest(
    dir: &Path,
    base_manifest: &serde_json::Value,
    key: &str,
    value: serde_json::Value,
) -> TestResult {
    let mut m = base_manifest.clone();
    m[key] = value;
    std::fs::write(dir.join("manifest.json"), serde_json::to_string(&m)?)?;
    Ok(())
}
