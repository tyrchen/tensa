//! Native zero-PyTorch GPU audio quality, speaker identity (ABX anti-spoofing), prosody
//! naturalness, and bilingual ASR verification (`tensa audio-verify`).
//!
//! Combines five pure-Rust verification engines in one single-pass Metal/CUDA CLI:
//! 1. **Spectral Buzz Audit** (`spectral_audit`): Welch PSD narrowband metallic spikes, 4-band
//!    energy balance, 80 Hz buzz modulation, and 80-bin Log-Mel harmonic sharpness (`df_sharp`).
//! 2. **Prosody & Native Cadence Audit** (`prosody_audit_16k`): YIN F0 median/IQR/range,
//!    normalized-RMS intra-sentence silence ratio (`InSil%`), pause counts, and effective speaking
//!    rate — catches exaggerated foreign-accent cadence & choppy word-by-word reading.
//! 3. **UTMOS22 Neural MOS** (`Utmos22`): exact Wav2Vec2-Base + BiLSTM naturalness MOS
//!    (`1.0..=5.0`).
//! 4. **CAM++ Speaker Identity + ABX Impostor Margin** (`CampPlus`): bilingual zh+en 192-d cosine
//!    similarity against `--ref-dir` AND anti-spoofing margin `S(target) - max(S(impostor))`
//!    against `--impostor-dir`.
//! 5. **Cohere-ASR 2.0 Nano** (`TranscribeEngine`): bilingual zh+en transcription & normalized CER.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::print_stdout, clippy::print_stderr)]

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};
use clap::Args;
use serde::Deserialize;
#[cfg(any(target_os = "macos", feature = "cuda"))]
use tensa_audio_train::utmos::load_utmos22_default;
use tensa_audio_train::{
    load_tcdat,
    verify::{
        AudioVerifyGates, ClipVerifyReport, DirVerifyReport, load_wav_mono, normalized_cer,
        prosody_audit_16k, resample_to_16k, spectral_audit,
    },
};

/// CLI arguments for `tensa audio-verify`.
#[derive(Debug, Args)]
pub struct AudioVerifyArgs {
    /// One or more WAV files, directories, or `.tcdat` files to evaluate.
    #[arg(required = true)]
    pub inputs: Vec<PathBuf>,

    /// Reference speaker WAV directory, single WAV, or `.tcdat` for CAM++ similarity & ref F0.
    #[arg(long)]
    pub ref_dir: Option<PathBuf>,

    /// One or more impostor/base-speaker directories (or WAVs) for ABX anti-spoofing margin
    /// (`S(target) - max(S(impostor))`). Repeatable.
    #[arg(long = "impostor-dir")]
    pub impostor_dirs: Vec<PathBuf>,

    /// Optional gold native-prosody reference directory with matching clip stems for duration
    /// ratio.
    #[arg(long)]
    pub gold_dir: Option<PathBuf>,

    /// Optional JSON manifest mapping clip stems to reference text (`[{"name","text","is_en"}]`
    /// or `{"name": "text"}`) for Cohere-ASR bilingual CER & speaking-rate evaluation.
    #[arg(long)]
    pub manifest: Option<PathBuf>,

    /// Path to `utmos22_strong.safetensors` (defaults to
    /// `~/.cache/tensa/models/utmos22_strong.safetensors`).
    #[arg(long)]
    pub utmos_model: Option<PathBuf>,

    /// Path to `campplus_cn_en.safetensors` (auto-detected if omitted).
    #[arg(long)]
    pub campplus_model: Option<PathBuf>,

    /// Local snapshot directory for Cohere Transcribe 2.0 Nano (auto-detected from HF cache if
    /// omitted).
    #[arg(long)]
    pub asr_model_dir: Option<PathBuf>,

    /// Disable UTMOS22 neural MOS scoring.
    #[arg(long)]
    pub no_utmos: bool,

    /// Disable CAM++ speaker verification.
    #[arg(long)]
    pub no_speaker: bool,

    /// Disable Cohere-ASR intelligibility / CER evaluation.
    #[arg(long)]
    pub no_asr: bool,

    /// Print per-clip detailed breakdown (default: true for single input, compact for multiple).
    #[arg(long)]
    pub verbose_clips: bool,

    /// Minimum mean UTMOS22 score required to pass.
    #[arg(long, default_value_t = 3.25)]
    pub min_utmos_mean: f32,

    /// Minimum single-clip UTMOS22 floor required to pass.
    #[arg(long, default_value_t = 2.85)]
    pub min_utmos_floor: f32,

    /// Minimum mean CAM++ speaker cosine similarity required to pass.
    #[arg(long, default_value_t = 0.62)]
    pub min_spk_mean: f32,

    /// Minimum single-clip CAM++ speaker cosine similarity floor required to pass.
    #[arg(long, default_value_t = 0.48)]
    pub min_spk_floor: f32,

    /// Minimum mean ABX impostor margin `S(target) - max(S(impostor))` required when
    /// `--impostor-dir` is set.
    #[arg(long, default_value_t = 0.38)]
    pub min_abx_margin: f32,

    /// Maximum allowed absolute median F0 deviation from `--ref-dir` speaker median F0 (Hz).
    #[arg(long, default_value_t = 8.0)]
    pub max_f0_diff_hz: f32,

    /// Maximum allowed mean voiced F0 IQR (Hz) (catches exaggerated foreign/broadcast pitch
    /// swings).
    #[arg(long, default_value_t = 45.0)]
    pub max_f0_iqr_hz: f32,

    /// Maximum allowed mean intra-sentence silence ratio (`0.0..=1.0`).
    #[arg(long, default_value_t = 0.16)]
    pub max_inner_sil: f32,

    /// Maximum allowed mean intra-sentence pause count (`>= 80 ms` runs).
    #[arg(long, default_value_t = 2.3)]
    pub max_inner_pauses: f32,

    /// Maximum mean normalized ASR CER (`0.0..=1.0`) allowed to pass.
    #[arg(long, default_value_t = 0.075)]
    pub max_cer: f32,

    /// Maximum mean high-frequency narrowband metallic spike (dB) allowed to pass.
    #[arg(long, default_value_t = 8.2)]
    pub max_spike_db: f32,

    /// Minimum mean Log-Mel frequency harmonic sharpness `df_sharp` required to pass.
    #[arg(long, default_value_t = 0.34)]
    pub min_df_sharp: f32,

    /// Optional output path to write the full JSON verification report.
    #[arg(long)]
    pub json: Option<PathBuf>,

    /// Always exit with status 0 even when hard quality gates fail (useful for batch comparison).
    #[arg(long)]
    pub no_fail: bool,
}

#[derive(Debug, Clone)]
struct ManifestEntry {
    text: String,
    is_en: bool,
    n_chars: usize,
}

#[derive(Debug, Deserialize)]
struct ManifestRow {
    name: String,
    text: String,
    #[serde(default)]
    is_en: Option<bool>,
}

fn count_spoken_chars(s: &str) -> usize {
    s.chars()
        .filter(|c| c.is_alphanumeric() || ('\u{4e00}'..='\u{9fff}').contains(c))
        .count()
}

fn load_manifest(path: &Path) -> Result<BTreeMap<String, ManifestEntry>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read manifest {}", path.display()))?;
    let val: serde_json::Value = serde_json::from_str(&raw)
        .with_context(|| format!("invalid JSON in {}", path.display()))?;
    let mut map = BTreeMap::new();
    if val.is_array() {
        let rows: Vec<ManifestRow> = serde_json::from_value(val)?;
        for r in rows {
            let is_en = r.is_en.unwrap_or_else(|| {
                !r.text
                    .chars()
                    .any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c))
            });
            let n_chars = count_spoken_chars(&r.text);
            map.insert(
                r.name,
                ManifestEntry {
                    text: r.text,
                    is_en,
                    n_chars,
                },
            );
        }
    } else if let Some(obj) = val.as_object() {
        for (k, v) in obj {
            if let Some(text) = v.as_str() {
                let is_en = !text.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c));
                let n_chars = count_spoken_chars(text);
                map.insert(
                    k.clone(),
                    ManifestEntry {
                        text: text.to_string(),
                        is_en,
                        n_chars,
                    },
                );
            }
        }
    } else {
        bail!("manifest must be a JSON array or object");
    }
    Ok(map)
}

fn collect_wavs(input: &Path) -> Result<Vec<PathBuf>> {
    if input.is_file() {
        return Ok(vec![input.to_path_buf()]);
    }
    if !input.is_dir() {
        bail!("input path does not exist: {}", input.display());
    }
    let mut wavs = Vec::new();
    for entry in std::fs::read_dir(input)? {
        let path = entry?.path();
        if path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
        {
            wavs.push(path);
        }
    }
    wavs.sort();
    Ok(wavs)
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
fn default_utmos_path() -> Option<PathBuf> {
    let home = dirs::home_dir()?;
    let p = home.join(".cache/tensa/models/utmos22_strong.safetensors");
    p.exists().then_some(p)
}

#[cfg(feature = "indextts")]
fn default_campplus_path() -> Option<PathBuf> {
    let home = dirs::home_dir()?;
    let candidates = [
        home.join("Library/Application Support/Sona/models/campplus_cn_en.safetensors"),
        home.join(".cache/tensa/models/campplus_cn_en.safetensors"),
        home.join(".cache/index-tts-rs/models/raw/campplus.safetensors"),
    ];
    candidates.into_iter().find(|p| p.exists())
}

#[cfg(feature = "asr")]
fn default_asr_dir() -> Option<PathBuf> {
    let home = dirs::home_dir()?;
    let snaps = home
        .join(".cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0-nano/snapshots");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(snaps)
        .ok()?
        .filter_map(std::result::Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs.into_iter().last()
}

#[cfg(feature = "indextts")]
fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = v
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    if norm < 1e-12 {
        return vec![0.0; v.len()];
    }
    v.iter().map(|&x| (f64::from(x) / norm) as f32).collect()
}

#[cfg(feature = "indextts")]
fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..n {
        dot += f64::from(a[i]) * f64::from(b[i]);
        na += f64::from(a[i]) * f64::from(a[i]);
        nb += f64::from(b[i]) * f64::from(b[i]);
    }
    let denom = (na * nb).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

#[cfg(feature = "indextts")]
fn extract_campplus_emb(
    camp: &tensa_index_tts::core::models::CampPlus,
    rt: &std::sync::Arc<tensa_index_tts::core::models::CoreMetal>,
    wav_16k: &[f32],
) -> Result<Vec<f32>> {
    use tensa_index_tts::core::{dsp::fbank::campplus_fbank, models::Tensor};
    let fbank = campplus_fbank(wav_16k).map_err(|e| anyhow::anyhow!("campplus fbank: {e}"))?;
    let fbank_arr = Tensor::from_f32_slice(rt, &fbank.data, &[1, fbank.num_frames, 80])
        .map_err(|e| anyhow::anyhow!("campplus tensor: {e}"))?;
    let style = camp
        .forward(&fbank_arr)
        .map_err(|e| anyhow::anyhow!("campplus forward: {e}"))?;
    let emb = style
        .as_f32_slice()
        .map_err(|e| anyhow::anyhow!("campplus read: {e}"))?;
    Ok(l2_normalize(emb))
}

#[cfg(feature = "indextts")]
fn build_centroid_and_f0(
    camp: &tensa_index_tts::core::models::CampPlus,
    rt: &std::sync::Arc<tensa_index_tts::core::models::CoreMetal>,
    src: &Path,
) -> Result<(Vec<f32>, Option<f32>, usize)> {
    let mut centroid = vec![0.0f64; 192];
    let mut f0s = Vec::new();
    let mut count = 0usize;
    let mut feed = |w: &[f32], sr: u32| -> Result<()> {
        let w16 = resample_to_16k(w, sr)?;
        if w16.len() < 3200 {
            return Ok(());
        }
        let emb = extract_campplus_emb(camp, rt, &w16)?;
        for (acc, &v) in centroid.iter_mut().zip(&emb) {
            *acc += f64::from(v);
        }
        let p = prosody_audit_16k(&w16, None);
        if p.f0_med_hz > 1.0 {
            f0s.push(p.f0_med_hz);
        }
        count += 1;
        Ok(())
    };
    if src
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("tcdat"))
    {
        let exs = load_tcdat(src)?;
        for ex in exs.iter().take(40) {
            feed(&ex.wav, 24_000)?;
        }
    } else {
        for rw in collect_wavs(src)? {
            let (w, sr) = load_wav_mono(&rw)?;
            feed(&w, sr)?;
        }
    }
    if count == 0 {
        bail!("no valid >=0.2s clips in {}", src.display());
    }
    let mean_vec: Vec<f32> = centroid
        .iter()
        .map(|&v| (v / count as f64) as f32)
        .collect();
    let ref_f0 = if f0s.is_empty() {
        None
    } else {
        f0s.sort_by(f32::total_cmp);
        Some(f0s[f0s.len() / 2])
    };
    Ok((l2_normalize(&mean_vec), ref_f0, count))
}

/// Runs pure-Rust GPU audio verification (`tensa audio-verify`).
#[allow(clippy::too_many_lines)]
pub fn run_audio_verify(args: AudioVerifyArgs) -> Result<()> {
    let manifest = match &args.manifest {
        Some(p) => Some(load_manifest(p)?),
        None => None,
    };

    // Preload optional gold native reference active durations by stem
    let mut gold_durs: BTreeMap<String, f32> = BTreeMap::new();
    if let Some(gold_dir) = &args.gold_dir {
        for gw in collect_wavs(gold_dir)? {
            let stem = gw
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            let (w, sr) = load_wav_mono(&gw)?;
            let w16 = resample_to_16k(&w, sr)?;
            let p = prosody_audit_16k(&w16, None);
            if p.active_dur_s > 0.2 {
                gold_durs.insert(stem, p.active_dur_s);
            }
        }
    }

    // 1. Load UTMOS22 on GPU if enabled
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    let utmos = if args.no_utmos {
        None
    } else {
        let p = args.utmos_model.clone().or_else(default_utmos_path);
        match p {
            Some(path) => {
                eprintln!(
                    "[audio-verify] loading UTMOS22 (Metal) from {}",
                    path.display()
                );
                Some(load_utmos22_default(&path).context("failed to load UTMOS22")?)
            }
            None => {
                eprintln!("[audio-verify] UTMOS22 weights not found; skipping UTMOS");
                None
            }
        }
    };

    // 2. Load CAM++, target centroid (+ ref F0), and optional impostor centroids
    #[cfg_attr(not(feature = "indextts"), allow(unused_mut))]
    let mut ref_f0_med_hz: Option<f32> = None;
    #[cfg(feature = "indextts")]
    let speaker_ctx = match (&args.ref_dir, args.no_speaker) {
        (Some(ref_dir), false) => {
            let camp_path = args.campplus_model.clone().or_else(default_campplus_path);
            match camp_path {
                Some(path) => {
                    eprintln!(
                        "[audio-verify] loading CAM++ (Metal) from {}",
                        path.display()
                    );
                    let camp = tensa_index_tts::core::models::CampPlus::load_from_path(&path)
                        .map_err(|e| anyhow::anyhow!("failed to load CAM++: {e}"))?;
                    let rt = tensa_index_tts::core::models::CoreMetal::shared()
                        .map_err(|e| anyhow::anyhow!("CoreMetal::shared: {e}"))?;
                    let (centroid_norm, rf0, count) = build_centroid_and_f0(&camp, &rt, ref_dir)?;
                    ref_f0_med_hz = rf0;
                    eprintln!(
                        "[audio-verify] target speaker centroid built from {count} clips (ref \
                         F0_med={:.1} Hz)",
                        rf0.unwrap_or(0.0)
                    );
                    let mut impostors = Vec::with_capacity(args.impostor_dirs.len());
                    for imp in &args.impostor_dirs {
                        let (ic, _, icnt) = build_centroid_and_f0(&camp, &rt, imp)?;
                        eprintln!(
                            "[audio-verify] impostor centroid built from {icnt} clips in {}",
                            imp.display()
                        );
                        impostors.push(ic);
                    }
                    Some((camp, rt, centroid_norm, impostors))
                }
                None => {
                    eprintln!(
                        "[audio-verify] CAM++ weights not found; skipping speaker similarity"
                    );
                    None
                }
            }
        }
        _ => None,
    };

    // 3. Load Cohere-ASR 2.0 Nano if manifest is provided
    #[cfg(feature = "asr")]
    let mut asr_engine = if args.no_asr || manifest.is_none() {
        None
    } else {
        let dir = args.asr_model_dir.clone().or_else(default_asr_dir);
        match dir {
            Some(path) => {
                eprintln!(
                    "[audio-verify] loading Cohere-ASR (Metal) from {}",
                    path.display()
                );
                let cfg = tensa_cohere_asr::engine::EngineConfig::default();
                let eng = tensa_cohere_asr::engine::TranscribeEngine::from_local(&path, cfg)
                    .map_err(|e| anyhow::anyhow!("failed to load Cohere-ASR: {e}"))?;
                Some(eng)
            }
            None => {
                eprintln!("[audio-verify] Cohere-ASR snapshot not found; skipping ASR");
                None
            }
        }
    };

    let gates = AudioVerifyGates {
        utmos_mean_min: args.min_utmos_mean,
        utmos_min_floor: args.min_utmos_floor,
        speaker_sim_mean_min: args.min_spk_mean,
        speaker_sim_min_floor: args.min_spk_floor,
        abx_margin_mean_min: args.min_abx_margin,
        ref_f0_med_hz,
        f0_med_max_diff_hz: args.max_f0_diff_hz,
        f0_iqr_max_hz: args.max_f0_iqr_hz,
        inner_sil_max: args.max_inner_sil,
        inner_pauses_max: args.max_inner_pauses,
        asr_cer_mean_max: args.max_cer,
        spike_db_mean_max: args.max_spike_db,
        df_sharp_mean_min: args.min_df_sharp,
    };

    let show_clips = args.verbose_clips || args.inputs.len() == 1;
    let mut reports = Vec::with_capacity(args.inputs.len());

    for input in &args.inputs {
        let label = input
            .file_name()
            .and_then(|s| s.to_str())
            .map_or_else(|| input.display().to_string(), ToString::to_string);

        let loaded_clips: Vec<(String, Vec<f32>, u32)> = if input
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("tcdat"))
        {
            let exs = load_tcdat(input)?;
            let start = exs.len().saturating_sub(10);
            exs[start..]
                .iter()
                .enumerate()
                .map(|(i, ex)| (format!("gt_heldout_{:02}", i + 1), ex.wav.clone(), 24_000))
                .collect()
        } else {
            let wavs = collect_wavs(input)?;
            let mut out = Vec::with_capacity(wavs.len());
            for p in wavs {
                let stem = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("clip")
                    .to_string();
                let (w, sr) = load_wav_mono(&p)?;
                out.push((stem, w, sr));
            }
            out
        };
        if loaded_clips.is_empty() {
            bail!("no audio clips found in {}", input.display());
        }

        let mut clip_reports = Vec::with_capacity(loaded_clips.len());
        for (stem, wav, sr) in &loaded_clips {
            let spec = spectral_audit(wav, *sr);
            let wav_16k = resample_to_16k(wav, *sr)?;
            let text_chars = manifest
                .as_ref()
                .and_then(|m| m.get(stem.as_str()))
                .map(|e| e.n_chars);
            let pros = prosody_audit_16k(&wav_16k, text_chars);
            let gold_dur_ratio = gold_durs
                .get(stem.as_str())
                .map(|&gd| pros.active_dur_s / gd);

            #[cfg(any(target_os = "macos", feature = "cuda"))]
            let utmos_score = match &utmos {
                Some(m) if wav_16k.len() >= 400 => Some(m.score_16k(&wav_16k)?),
                _ => None,
            };
            #[cfg(not(any(target_os = "macos", feature = "cuda")))]
            let utmos_score: Option<f32> = None;

            #[cfg(feature = "indextts")]
            let (speaker_sim, impostor_sim, abx_margin) = match &speaker_ctx {
                Some((camp, rt, centroid, impostors)) if wav_16k.len() >= 3200 => {
                    let emb = extract_campplus_emb(camp, rt, &wav_16k)?;
                    let s_self = cosine_sim(&emb, centroid);
                    let s_imp = impostors
                        .iter()
                        .map(|ic| cosine_sim(&emb, ic))
                        .reduce(f32::max);
                    let margin = s_imp.map(|im| s_self - im);
                    (Some(s_self), s_imp, margin)
                }
                _ => (None, None, None),
            };
            #[cfg(not(feature = "indextts"))]
            let (speaker_sim, impostor_sim, abx_margin): (
                Option<f32>,
                Option<f32>,
                Option<f32>,
            ) = (None, None, None);

            #[cfg(feature = "asr")]
            let (asr_text, asr_cer) = match (&mut asr_engine, &manifest) {
                (Some(eng), Some(mf)) => {
                    if let Some(entry) = mf.get(stem.as_str()) {
                        let mut opts = tensa_cohere_asr::engine::TranscribeOptions::default();
                        opts.language = if entry.is_en {
                            tensa_cohere_asr::engine::Language::En
                        } else {
                            tensa_cohere_asr::engine::Language::Zh
                        };
                        opts.timestamps = false;
                        opts.dither = 0.0;
                        let res = eng
                            .transcribe_samples_16k(&wav_16k, &opts)
                            .map_err(|e| anyhow::anyhow!("ASR failed on {stem}: {e}"))?;
                        let cer = normalized_cer(&entry.text, &res.text);
                        (Some(res.text), Some(cer))
                    } else {
                        (None, None)
                    }
                }
                _ => (None, None),
            };
            #[cfg(not(feature = "asr"))]
            let (asr_text, asr_cer): (Option<String>, Option<f32>) = (None, None);

            clip_reports.push(ClipVerifyReport {
                name: stem.clone(),
                spectral: spec,
                prosody: pros,
                utmos: utmos_score,
                speaker_sim,
                impostor_sim,
                abx_margin,
                gold_dur_ratio,
                asr_text,
                asr_cer,
            });
        }

        let report = DirVerifyReport::evaluate(label, clip_reports, &gates);

        if show_clips {
            println!("\n=== {} ({} clips) ===", report.label, report.clips.len());
            println!(
                "{:<16} {:>5} {:>5} {:>6} {:>6} {:>5} {:>5} {:>5} {:>3} {:>5} {:>6}  ASR",
                "Clip", "UTMOS", "CAM++", "ABX", "F0", "IQR", "InSil", "Pau", "Spk", "CER%", "Rate"
            );
            println!("{}", "-".repeat(108));
            for c in &report.clips {
                let u = c
                    .utmos
                    .map_or_else(|| "  -  ".into(), |v| format!("{v:5.2}"));
                let s = c
                    .speaker_sim
                    .map_or_else(|| "  -  ".into(), |v| format!("{v:5.3}"));
                let abx = c
                    .abx_margin
                    .map_or_else(|| "   -  ".into(), |v| format!("{v:+6.3}"));
                let cer = c
                    .asr_cer
                    .map_or_else(|| "  -  ".into(), |v| format!("{:4.1}%", v * 100.0));
                let rate = c
                    .prosody
                    .speech_rate_cps
                    .map_or_else(|| "  -   ".into(), |v| format!("{v:4.1}/s"));
                let txt = c.asr_text.as_deref().unwrap_or("");
                println!(
                    "{:<16} {} {} {} {:>5.0} {:>5.1} {:>4.1}% {:>3} {:>5.1} {} {}  {}",
                    c.name,
                    u,
                    s,
                    abx,
                    c.prosody.f0_med_hz,
                    c.prosody.f0_iqr_hz,
                    c.prosody.inner_sil_ratio * 100.0,
                    c.prosody.inner_pauses,
                    c.spectral.max_spike_db,
                    cer,
                    rate,
                    txt
                );
            }
        }
        reports.push(report);
    }

    println!("\n==================== PURE-RUST AUDIO VERIFY v2 SUMMARY ====================");
    println!(
        "{:<22} {:>2} {:>9} {:>11} {:>7} {:>5} {:>5} {:>5} {:>4} {:>5} {:>5}  Verdict",
        "Target", "N", "UTMOS", "CAM++", "ABX", "F0", "IQR", "InSil", "Pau", "Spk", "CER%"
    );
    println!("{}", "-".repeat(126));
    let mut all_passed = true;
    for r in &reports {
        let u = match (r.utmos_mean, r.utmos_min) {
            (Some(m), Some(mn)) => format!("{m:4.2}/{mn:4.2}"),
            _ => "    -    ".into(),
        };
        let s = match (r.speaker_sim_mean, r.speaker_sim_min) {
            (Some(m), Some(mn)) => format!("{m:5.3}/{mn:5.3}"),
            _ => "     -     ".into(),
        };
        let abx = r
            .abx_margin_mean
            .map_or_else(|| "   -   ".into(), |v| format!("{v:+7.3}"));
        let cer = r
            .asr_cer_mean
            .map_or_else(|| "  -  ".into(), |v| format!("{:4.1}%", v * 100.0));
        let verdict = if r.passed {
            "PASS".to_string()
        } else {
            all_passed = false;
            format!("FAIL ({})", r.failed_gates.join("; "))
        };
        println!(
            "{:<22} {:>2} {} {} {} {:>5.1} {:>5.1} {:>4.1}% {:>4.1} {:>5.1} {}  {}",
            r.label,
            r.clips.len(),
            u,
            s,
            abx,
            r.f0_med_mean,
            r.f0_iqr_mean,
            r.inner_sil_mean * 100.0,
            r.inner_pauses_mean,
            r.spike_db_mean,
            cer,
            verdict
        );
    }

    if let Some(json_path) = &args.json {
        if let Some(parent) = json_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(json_path, serde_json::to_string_pretty(&reports)?)?;
        eprintln!(
            "[audio-verify] wrote JSON report to {}",
            json_path.display()
        );
    }

    if !all_passed && !args.no_fail {
        bail!("audio verification gates FAILED");
    }
    Ok(())
}
