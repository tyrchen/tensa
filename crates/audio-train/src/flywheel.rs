//! Cross-modal Audio Self-Bootstrapping Flywheel (`clade:DES-556` §5, `clade:PLAN-127` Phase 5).
//!
//! Unifies Tensa's built-in TTS, ASR, UTMOS, and WeSpeaker primitives into two automated
//! closed-loop data flywheels:
//! 1. **TTS → ASR (`TtsToAsrPipeline`)**: Expands domain vocabulary/phrases into multi-speaker,
//!    multi-speed synthesis jobs, filters synthesized clips by UTMOS quality and duration hygiene,
//!    and exports zero-leakage `asr_train.jsonl` + `asr_eval.jsonl` ready for `tensa train asr`.
//! 2. **ASR + UTMOS + WeSpeaker → TTS (`AudioRewardScorer`)**: Combines transcription fidelity (`1
//!    - CER/WER`), naturalness (`(MOS - 1) / 4`), and speaker cosine similarity to select top TTS
//!    SFT targets and automatically mine `(chosen, rejected)` pairs for `tts_dpo.jsonl`.
#![forbid(unsafe_code)]

use std::{collections::HashSet, fs, io::Write, path::Path};

use serde::{Deserialize, Serialize};

use crate::{
    error::{AudioTrainError, Result},
    verify::normalized_cer,
};

const MAX_SYNTH_JOBS: usize = 100_000;
const MAX_AUDIO_CANDIDATES: usize = 100_000;
const MAX_TTS_GROUPS: usize = 50_000;

/// Synthesis specification emitted for each `(phrase, speaker, speed)` combination in TTS→ASR.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TtsSynthJobSpec {
    /// Deterministic clip ID.
    pub clip_id: String,
    /// Target transcript text to synthesize.
    pub text: String,
    /// Speaker profile name or reference voice path.
    pub speaker: String,
    /// Speech rate multiplier (`0.7..=1.4`).
    pub speed: f32,
    /// Target output WAV file path.
    pub wav_path: String,
}

/// One synthesized audio candidate scored with UTMOS and basic acoustic hygiene.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SynthesizedAsrCandidate {
    /// Path to synthesized audio file.
    pub audio_path: String,
    /// Exact ground-truth text synthesized.
    pub text: String,
    /// Predicted UTMOS naturalness score (`1.0..=5.0`).
    pub mos: f32,
    /// Audio duration in seconds.
    pub duration_s: f32,
    /// Optional speaker identifier.
    #[serde(default)]
    pub speaker: String,
    /// Optional Welch PSD / F0 acoustic anomaly flag (`true` = reject).
    #[serde(default)]
    pub acoustic_artifact_detected: bool,
}

/// Quality gates & split settings for [`build_asr_dataset_from_tts`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TtsToAsrConfig {
    /// Minimum UTMOS naturalness score required to keep a clip (`1.0..=5.0`, default `3.2`).
    #[serde(default = "default_min_mos")]
    pub min_mos: f32,
    /// Minimum audio duration in seconds (default `0.4`).
    #[serde(default = "default_min_dur")]
    pub min_duration_s: f32,
    /// Maximum audio duration in seconds (default `30.0`).
    #[serde(default = "default_max_dur")]
    pub max_duration_s: f32,
    /// Fraction of unique transcripts reserved for zero-leakage `asr_eval.jsonl` (`0.0..=0.5`).
    #[serde(default = "default_eval_fraction")]
    pub eval_fraction: f64,
    /// Deterministic split seed.
    #[serde(default = "default_seed")]
    pub seed: u64,
}

const fn default_min_mos() -> f32 {
    3.2
}
const fn default_min_dur() -> f32 {
    0.4
}
const fn default_max_dur() -> f32 {
    30.0
}
const fn default_eval_fraction() -> f64 {
    0.1
}
const fn default_seed() -> u64 {
    42
}

impl Default for TtsToAsrConfig {
    fn default() -> Self {
        Self {
            min_mos: default_min_mos(),
            min_duration_s: default_min_dur(),
            max_duration_s: default_max_dur(),
            eval_fraction: default_eval_fraction(),
            seed: default_seed(),
        }
    }
}

/// Summary report produced by [`build_asr_dataset_from_tts`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TtsToAsrReport {
    /// Total synthesized candidates inspected.
    pub total_candidates: usize,
    /// Rejected due to low UTMOS, bad duration, or acoustic buzz/artifact.
    pub rejected_quality: usize,
    /// Clean training ASR clips written to `asr_train.jsonl`.
    pub train_clips: usize,
    /// Held-out zero-text-overlap ASR clips written to `asr_eval.jsonl`.
    pub eval_clips: usize,
    /// Mean UTMOS of kept clips.
    pub mean_kept_mos: f32,
    /// Output training JSONL path.
    pub train_path: String,
    /// Output evaluation JSONL path.
    pub eval_path: String,
}

/// Generates a deterministic multi-speaker, multi-speed TTS synthesis schedule from domain phrases.
///
/// # Errors
/// Returns [`AudioTrainError::InvalidArg`] if `phrases` or `speakers` is empty.
pub fn plan_tts_synthesis_jobs(
    phrases: &[String],
    speakers: &[String],
    speeds: &[f32],
    audio_out_dir: &Path,
) -> Result<Vec<TtsSynthJobSpec>> {
    if phrases.is_empty() || speakers.is_empty() {
        return Err(AudioTrainError::InvalidArg(
            "phrases and speakers must be non-empty".to_owned(),
        ));
    }
    let effective_speeds = if speeds.is_empty() {
        &[1.0_f32][..]
    } else {
        speeds
    };
    let planned_total = phrases
        .len()
        .checked_mul(speakers.len())
        .and_then(|v| v.checked_mul(effective_speeds.len()))
        .ok_or_else(|| AudioTrainError::InvalidArg("synthesis grid size overflow".to_owned()))?;
    if planned_total > MAX_SYNTH_JOBS {
        return Err(AudioTrainError::InvalidArg(format!(
            "synthesis plan ({planned_total} jobs) exceeds cap ({MAX_SYNTH_JOBS})"
        )));
    }
    let mut specs = Vec::with_capacity(planned_total);
    let mut seq = 0usize;
    for phrase in phrases {
        let text = phrase.trim();
        if text.is_empty() {
            continue;
        }
        for spk in speakers {
            for &spd in effective_speeds {
                seq += 1;
                let clip_id = format!("synth_{seq:06}");
                let wav_path = audio_out_dir
                    .join(format!("{clip_id}.wav"))
                    .display()
                    .to_string();
                specs.push(TtsSynthJobSpec {
                    clip_id,
                    text: text.to_owned(),
                    speaker: spk.clone(),
                    speed: spd.clamp(0.7, 1.4),
                    wav_path,
                });
            }
        }
    }
    Ok(specs)
}

#[derive(Debug, Serialize)]
struct AsrManifestRow<'a> {
    /// Audio file path matching `tensa train asr` (`AsrPairRecord.audio`) and
    /// `detect_dataset_kind`.
    audio: &'a str,
    text: &'a str,
    mos: f32,
    duration_s: f32,
    speaker: &'a str,
}

/// Filters TTS-synthesized audio candidates by UTMOS and duration hygiene, groups by transcript so
/// no sentence leaks across splits, and writes `asr_train.jsonl` + `asr_eval.jsonl`.
///
/// # Errors
/// Returns [`AudioTrainError::InvalidArg`] on empty/oversized input or invalid config, or
/// propagates I/O.
#[allow(clippy::disallowed_methods)]
pub fn build_asr_dataset_from_tts(
    candidates: &[SynthesizedAsrCandidate],
    out_dir: &Path,
    cfg: &TtsToAsrConfig,
) -> Result<TtsToAsrReport> {
    if candidates.is_empty() || candidates.len() > MAX_AUDIO_CANDIDATES {
        return Err(AudioTrainError::InvalidArg(format!(
            "candidates must contain 1..={MAX_AUDIO_CANDIDATES} items"
        )));
    }
    if !(0.0..=0.5).contains(&cfg.eval_fraction) || !cfg.eval_fraction.is_finite() {
        return Err(AudioTrainError::InvalidArg(
            "evalFraction must be finite in 0.0..=0.5".to_owned(),
        ));
    }
    if !cfg.min_mos.is_finite() || !(1.0..=5.0).contains(&cfg.min_mos) {
        return Err(AudioTrainError::InvalidArg(
            "minMos must be finite in 1.0..=5.0".to_owned(),
        ));
    }
    if !cfg.min_duration_s.is_finite()
        || !cfg.max_duration_s.is_finite()
        || cfg.min_duration_s <= 0.0
        || cfg.min_duration_s > cfg.max_duration_s
    {
        return Err(AudioTrainError::InvalidArg(
            "duration bounds must be finite with 0 < minDurationS <= maxDurationS".to_owned(),
        ));
    }

    let mut kept: Vec<&SynthesizedAsrCandidate> = Vec::new();
    let mut rejected_quality = 0usize;
    let mut mos_sum = 0.0_f32;

    for c in candidates {
        let ok = !c.text.trim().is_empty()
            && !c.audio_path.trim().is_empty()
            && !c.acoustic_artifact_detected
            && c.mos.is_finite()
            && c.duration_s.is_finite()
            && c.mos >= cfg.min_mos
            && c.duration_s >= cfg.min_duration_s
            && c.duration_s <= cfg.max_duration_s;
        if ok {
            mos_sum += c.mos;
            kept.push(c);
        } else {
            rejected_quality += 1;
        }
    }

    // Group by normalized transcript text for strict zero-text-leakage train/eval split.
    let mut unique_texts: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for c in &kept {
        let k = c.text.trim().to_ascii_lowercase();
        if seen.insert(k.clone()) {
            unique_texts.push(k);
        }
    }
    let eval_text_count = if cfg.eval_fraction <= 0.0 || unique_texts.len() < 2 {
        0
    } else {
        ((unique_texts.len() as f64) * cfg.eval_fraction)
            .round()
            .clamp(1.0, (unique_texts.len() - 1) as f64) as usize
    };

    // Deterministic hash-order partition by seed.
    unique_texts.sort_by_key(|t| fnv1a_seeded(t.as_bytes(), cfg.seed));
    let eval_text_set: HashSet<&str> = unique_texts
        .iter()
        .take(eval_text_count)
        .map(String::as_str)
        .collect();

    let mut train_rows = Vec::new();
    let mut eval_rows = Vec::new();
    for c in &kept {
        let key = c.text.trim().to_ascii_lowercase();
        if eval_text_set.contains(key.as_str()) {
            eval_rows.push(*c);
        } else {
            train_rows.push(*c);
        }
    }

    fs::create_dir_all(out_dir)?;
    let train_path = out_dir.join("asr_train.jsonl");
    let eval_path = out_dir.join("asr_eval.jsonl");
    write_asr_jsonl(&train_path, &train_rows)?;
    write_asr_jsonl(&eval_path, &eval_rows)?;

    Ok(TtsToAsrReport {
        total_candidates: candidates.len(),
        rejected_quality,
        train_clips: train_rows.len(),
        eval_clips: eval_rows.len(),
        mean_kept_mos: if kept.is_empty() {
            0.0
        } else {
            mos_sum / (kept.len() as f32)
        },
        train_path: train_path.display().to_string(),
        eval_path: eval_path.display().to_string(),
    })
}

#[allow(clippy::disallowed_types)]
fn write_asr_jsonl(path: &Path, items: &[&SynthesizedAsrCandidate]) -> Result<()> {
    let mut f = fs::File::create(path)?;
    for c in items {
        let row = AsrManifestRow {
            audio: &c.audio_path,
            text: c.text.trim(),
            mos: c.mos,
            duration_s: c.duration_s,
            speaker: &c.speaker,
        };
        serde_json::to_writer(&mut f, &row)?;
        f.write_all(b"\n")?;
    }
    Ok(())
}

/// Multi-objective reward weights combining ASR fidelity, UTMOS quality, and WeSpeaker cosine.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AudioRewardWeights {
    /// Weight on `1.0 - normalized_cer(target, asr_transcript)`.
    #[serde(default = "default_w_asr")]
    pub asr_fidelity: f64,
    /// Weight on normalized UTMOS `(mos - 1.0) / 4.0`.
    #[serde(default = "default_w_mos")]
    pub utmos_quality: f64,
    /// Weight on WeSpeaker cosine similarity `max(0, cos(gen, ref))`.
    #[serde(default = "default_w_spk")]
    pub speaker_similarity: f64,
    /// Minimum composite reward required for a candidate to be selected as SFT/chosen.
    #[serde(default = "default_min_reward")]
    pub min_accept_reward: f64,
    /// Minimum reward margin `chosen - rejected` to emit a TTS DPO preference pair.
    #[serde(default = "default_dpo_margin")]
    pub min_dpo_margin: f64,
}

const fn default_w_asr() -> f64 {
    0.45
}
const fn default_w_mos() -> f64 {
    0.30
}
const fn default_w_spk() -> f64 {
    0.25
}
const fn default_min_reward() -> f64 {
    0.65
}
const fn default_dpo_margin() -> f64 {
    0.15
}

impl Default for AudioRewardWeights {
    fn default() -> Self {
        Self {
            asr_fidelity: default_w_asr(),
            utmos_quality: default_w_mos(),
            speaker_similarity: default_w_spk(),
            min_accept_reward: default_min_reward(),
            min_dpo_margin: default_dpo_margin(),
        }
    }
}

/// One candidate TTS generation evaluated by ASR, UTMOS, and WeSpeaker.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TtsRewardCandidate {
    /// Generated audio path.
    pub audio_path: String,
    /// ASR transcription of the generated clip.
    pub asr_transcript: String,
    /// UTMOS naturalness score (`1.0..=5.0`).
    pub mos: f32,
    /// WeSpeaker cosine similarity to reference speaker (`-1.0..=1.0`).
    pub speaker_cosine: f32,
}

/// Group of candidate TTS generations for one target prompt text.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TtsRewardGroup {
    /// Target script text.
    pub text: String,
    /// Candidate rollouts sampled from the TTS model.
    pub candidates: Vec<TtsRewardCandidate>,
}

/// Summary produced by [`mine_tts_preference_dataset`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TtsRewardFlywheelReport {
    /// Input prompt groups evaluated.
    pub total_groups: usize,
    /// Best accepted clips written to `tts_sft.jsonl`.
    pub sft_selected: usize,
    /// Preference pairs (`{ text, chosenAudio, rejectedAudio, chosenReward, rejectedReward }`)
    /// written to `tts_dpo.jsonl`.
    pub dpo_pairs: usize,
    /// Mean composite reward of chosen clips.
    pub mean_chosen_reward: f64,
    /// Output SFT JSONL path.
    pub sft_path: String,
    /// Output DPO JSONL path.
    pub dpo_path: String,
}

/// Computes the multi-objective composite audio reward in `0.0..=1.0`.
#[must_use]
pub fn score_tts_candidate(
    target_text: &str,
    cand: &TtsRewardCandidate,
    w: AudioRewardWeights,
) -> f64 {
    let raw_cer = f64::from(normalized_cer(target_text, &cand.asr_transcript));
    let cer = if raw_cer.is_finite() {
        raw_cer.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let asr_term = 1.0 - cer;
    let mos_f = if cand.mos.is_finite() {
        f64::from(cand.mos)
    } else {
        1.0
    };
    let mos_term = (mos_f - 1.0).clamp(0.0, 4.0) / 4.0;
    let spk_f = if cand.speaker_cosine.is_finite() {
        f64::from(cand.speaker_cosine)
    } else {
        0.0
    };
    let spk_term = spk_f.clamp(0.0, 1.0);
    let w_asr = if w.asr_fidelity.is_finite() {
        w.asr_fidelity.max(0.0)
    } else {
        0.0
    };
    let w_mos = if w.utmos_quality.is_finite() {
        w.utmos_quality.max(0.0)
    } else {
        0.0
    };
    let w_spk = if w.speaker_similarity.is_finite() {
        w.speaker_similarity.max(0.0)
    } else {
        0.0
    };
    let w_sum = (w_asr + w_mos + w_spk).max(1e-9);
    ((w_asr * asr_term + w_mos * mos_term + w_spk * spk_term) / w_sum).clamp(0.0, 1.0)
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct TtsSftRow<'a> {
    text: &'a str,
    audio_path: &'a str,
    reward: f64,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct TtsDpoRow<'a> {
    text: &'a str,
    chosen_audio: &'a str,
    rejected_audio: &'a str,
    chosen_reward: f64,
    rejected_reward: f64,
}

/// Scores every TTS candidate group using ASR+UTMOS+WeSpeaker composite reward and writes
/// `tts_sft.jsonl` (Rejection Sampling SFT) + `tts_dpo.jsonl` (preference alignment pairs).
///
/// # Errors
/// Returns [`AudioTrainError::InvalidArg`] on empty input or propagates I/O errors.
#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
pub fn mine_tts_preference_dataset(
    groups: &[TtsRewardGroup],
    out_dir: &Path,
    weights: AudioRewardWeights,
) -> Result<TtsRewardFlywheelReport> {
    if groups.is_empty() || groups.len() > MAX_TTS_GROUPS {
        return Err(AudioTrainError::InvalidArg(format!(
            "groups must contain 1..={MAX_TTS_GROUPS} items"
        )));
    }
    for (val, label) in [
        (weights.asr_fidelity, "asrFidelity"),
        (weights.utmos_quality, "utmosQuality"),
        (weights.speaker_similarity, "speakerSimilarity"),
        (weights.min_accept_reward, "minAcceptReward"),
        (weights.min_dpo_margin, "minDpoMargin"),
    ] {
        if !val.is_finite() || val < 0.0 {
            return Err(AudioTrainError::InvalidArg(format!(
                "{label} must be finite >= 0.0"
            )));
        }
    }
    if weights.asr_fidelity + weights.utmos_quality + weights.speaker_similarity <= 0.0 {
        return Err(AudioTrainError::InvalidArg(
            "at least one reward weight must be > 0.0".to_owned(),
        ));
    }
    fs::create_dir_all(out_dir)?;
    let sft_path = out_dir.join("tts_sft.jsonl");
    let dpo_path = out_dir.join("tts_dpo.jsonl");
    let mut sft_file = fs::File::create(&sft_path)?;
    let mut dpo_file = fs::File::create(&dpo_path)?;

    let mut sft_selected = 0usize;
    let mut dpo_pairs = 0usize;
    let mut chosen_reward_sum = 0.0_f64;

    for g in groups {
        if g.candidates.is_empty() || g.text.trim().is_empty() {
            continue;
        }
        let mut scored: Vec<(&TtsRewardCandidate, f64)> = g
            .candidates
            .iter()
            .map(|c| (c, score_tts_candidate(&g.text, c, weights)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        let (best, best_r) = scored[0];
        let (worst, worst_r) = scored[scored.len() - 1];

        if best_r >= weights.min_accept_reward {
            serde_json::to_writer(
                &mut sft_file,
                &TtsSftRow {
                    text: g.text.trim(),
                    audio_path: &best.audio_path,
                    reward: best_r,
                },
            )?;
            sft_file.write_all(b"\n")?;
            sft_selected += 1;
            chosen_reward_sum += best_r;
        }
        if best_r >= weights.min_accept_reward
            && best_r - worst_r >= weights.min_dpo_margin
            && best.audio_path != worst.audio_path
        {
            serde_json::to_writer(
                &mut dpo_file,
                &TtsDpoRow {
                    text: g.text.trim(),
                    chosen_audio: &best.audio_path,
                    rejected_audio: &worst.audio_path,
                    chosen_reward: best_r,
                    rejected_reward: worst_r,
                },
            )?;
            dpo_file.write_all(b"\n")?;
            dpo_pairs += 1;
        }
    }

    Ok(TtsRewardFlywheelReport {
        total_groups: groups.len(),
        sft_selected,
        dpo_pairs,
        mean_chosen_reward: if sft_selected == 0 {
            0.0
        } else {
            chosen_reward_sum / (sft_selected as f64)
        },
        sft_path: sft_path.display().to_string(),
        dpo_path: dpo_path.display().to_string(),
    })
}

fn fnv1a_seeded(bytes: &[u8], seed: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ seed;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;

    #[test]
    fn test_audio_cross_modal_flywheel_both_directions() {
        let dir =
            std::env::temp_dir().join(format!("tensa_audio_flywheel_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        // 1. TTS -> ASR planning + UTMOS filtering + zero-text-leakage split
        let jobs = plan_tts_synthesis_jobs(
            &[
                "myocardial infarction".to_owned(),
                "troponin levels".to_owned(),
            ],
            &["spk_a".to_owned(), "spk_b".to_owned()],
            &[0.9, 1.1],
            &dir.join("wavs"),
        )
        .expect("plan succeeds");
        assert_eq!(jobs.len(), 8);

        let cands = vec![
            SynthesizedAsrCandidate {
                audio_path: "a1.wav".to_owned(),
                text: "myocardial infarction".to_owned(),
                mos: 4.1,
                duration_s: 1.8,
                speaker: "spk_a".to_owned(),
                acoustic_artifact_detected: false,
            },
            SynthesizedAsrCandidate {
                audio_path: "a2.wav".to_owned(),
                text: "myocardial infarction".to_owned(),
                mos: 2.1, // filtered out by UTMOS < 3.2
                duration_s: 1.8,
                speaker: "spk_b".to_owned(),
                acoustic_artifact_detected: false,
            },
            SynthesizedAsrCandidate {
                audio_path: "b1.wav".to_owned(),
                text: "troponin levels".to_owned(),
                mos: 4.3,
                duration_s: 1.4,
                speaker: "spk_a".to_owned(),
                acoustic_artifact_detected: false,
            },
        ];
        let asr_rep = build_asr_dataset_from_tts(
            &cands,
            &dir.join("asr"),
            &TtsToAsrConfig {
                eval_fraction: 0.5,
                ..TtsToAsrConfig::default()
            },
        )
        .expect("asr build succeeds");
        assert_eq!(asr_rep.rejected_quality, 1);
        assert_eq!(asr_rep.train_clips, 1);
        assert_eq!(asr_rep.eval_clips, 1);

        // 2. ASR + UTMOS + WeSpeaker -> TTS SFT + DPO mining
        let groups = vec![TtsRewardGroup {
            text: "欢迎使用天算引擎".to_owned(),
            candidates: vec![
                TtsRewardCandidate {
                    audio_path: "good.wav".to_owned(),
                    asr_transcript: "欢迎使用天算引擎".to_owned(),
                    mos: 4.4,
                    speaker_cosine: 0.92,
                },
                TtsRewardCandidate {
                    audio_path: "stutter.wav".to_owned(),
                    asr_transcript: "欢欢使用算擎".to_owned(),
                    mos: 2.5,
                    speaker_cosine: 0.55,
                },
            ],
        }];
        let tts_rep =
            mine_tts_preference_dataset(&groups, &dir.join("tts"), AudioRewardWeights::default())
                .expect("tts mining succeeds");
        assert_eq!(tts_rep.sft_selected, 1);
        assert_eq!(tts_rep.dpo_pairs, 1);
        assert!(tts_rep.mean_chosen_reward > 0.85);

        let _ = fs::remove_dir_all(&dir);
    }
}
