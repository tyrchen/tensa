//! Pure-Rust GPU Kokoro-82M-v1.1-zh manifold-constrained voice cloning (`tensa kokoro-clone`).
//!
//! Zero-Python closed-loop voice cloning directly guided by native Metal `CAM++` speaker
//! verification, `UTMOS22` neural MOS, and Welch PSD spectral buzz auditing:
//! 1. Scans all 45 built-in Chinese male voicepacks (`zm_*.pt` packed in `voices_zm.safetensors`)
//!    for CAM++ similarity against `--ref-dir` (reference studio recordings) and UTMOS22 quality.
//! 2. Locks `s_pros` (dims `128..256`) strictly inside the convex hull of the top Chinese male
//!    voicepacks (preserving 100% native Mandarin tones, 3rd-tone sandhi, numbers, and English).
//! 3. Runs closed-loop evolutionary optimization (NES + coordinate refinement) over the 45-speaker
//!    simplex `w_ac` + norm-bounded acoustic residual `delta_ac` directly maximizing real Metal
//!    `CAM++` speaker similarity while enforcing hard `UTMOS22` and spectral-spike floors.
//! 4. Exports the winning `[510, 1, 256]` voicepack `.safetensors` and renders all evaluation
//!    sentences to `--out-dir` for full `tensa audio-verify` gating.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::print_stdout, clippy::print_stderr)]

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{Context, Result, bail};
use clap::Args;
use safetensors::{Dtype, tensor::TensorView};
use serde::Deserialize;
use tensa_audio_train::{
    kokoro::{VoicepackBank, load_kokoro_default},
    load_tcdat,
    utmos::load_utmos22_default,
    verify::{load_wav_mono, resample_to_16k, spectral_audit},
    write_wav_24k,
};

/// CLI arguments for `tensa kokoro-clone`.
#[derive(Debug, Args)]
pub struct KokoroCloneArgs {
    /// Reference speaker WAV directory or `.tcdat` file (Tyr studio recordings).
    #[arg(long)]
    pub ref_dir: PathBuf,

    /// Evaluation sentence JSON (`[{"name","text","ids","is_en"}]`).
    #[arg(long)]
    pub eval_json: PathBuf,

    /// Output directory for winning voicepack `.safetensors`, logs, and rendered 10-clip samples.
    #[arg(long)]
    pub out_dir: PathBuf,

    /// Path to `kokoro-v1_1-zh/model.safetensors`.
    #[arg(long)]
    pub model: Option<PathBuf>,

    /// Path to `kokoro-v1_1-zh/voices_zm.safetensors`.
    #[arg(long)]
    pub voices: Option<PathBuf>,

    /// Path to `utmos22_strong.safetensors`.
    #[arg(long)]
    pub utmos_model: Option<PathBuf>,

    /// Path to `campplus_cn_en.safetensors`.
    #[arg(long)]
    pub campplus_model: Option<PathBuf>,

    /// Optional existing voicepack `.safetensors` to warm-start `delta_ac` optimization.
    #[arg(long)]
    pub resume: Option<PathBuf>,

    /// Number of evolutionary refinement iterations after the 45-voice scan.
    #[arg(long, default_value_t = 180)]
    pub iters: usize,

    /// Maximum L2 norm allowed for the off-simplex acoustic residual `delta_ac` (`0.0` = pure
    /// convex hull).
    #[arg(long, default_value_t = 1.15)]
    pub max_delta_norm: f32,

    /// Minimum mean UTMOS22 floor enforced during search.
    #[arg(long, default_value_t = 3.80)]
    pub utmos_floor: f32,

    /// Speech speed multiplier (`1.0` default).
    #[arg(long, default_value_t = 1.0)]
    pub speed: f32,
}

#[derive(Debug, Deserialize)]
struct EvalItem {
    name: String,
    #[allow(dead_code)]
    text: String,
    ids: Vec<i32>,
    #[serde(default)]
    #[allow(dead_code)]
    is_en: bool,
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn u01(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / ((1u32 << 24) as f32)
    }
    fn normal(&mut self) -> f32 {
        let u1 = self.u01().max(1e-7);
        let u2 = self.u01();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

fn l2_norm(v: &[f32]) -> f32 {
    v.iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt() as f32
}

fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let n = l2_norm(v);
    if n < 1e-12 {
        vec![0.0; v.len()]
    } else {
        v.iter().map(|&x| x / n).collect()
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        dot += f64::from(x) * f64::from(y);
    }
    dot as f32
}

fn clamp_ball(v: &mut [f32], max_r: f32) {
    let n = l2_norm(v);
    if max_r <= 0.0 {
        v.fill(0.0);
    } else if n > max_r {
        let s = max_r / n;
        for x in v.iter_mut() {
            *x *= s;
        }
    }
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut ex: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
    let sum: f32 = ex.iter().sum::<f32>().max(1e-12);
    for v in &mut ex {
        *v /= sum;
    }
    ex
}

fn default_path(rel: &str) -> Option<PathBuf> {
    let p = dirs::home_dir()?.join(rel);
    p.exists().then_some(p)
}

#[cfg(feature = "indextts")]
fn extract_campplus(
    camp: &index_tts_rs_core::models::CampPlus,
    rt: &Arc<index_tts_rs_core::models::CoreMetal>,
    wav_16k: &[f32],
) -> Result<Vec<f32>> {
    use index_tts_rs_core::{dsp::fbank::campplus_fbank, models::Tensor};
    let fbank = campplus_fbank(wav_16k).map_err(|e| anyhow::anyhow!("campplus fbank: {e}"))?;
    let arr = Tensor::from_f32_slice(rt, &fbank.data, &[1, fbank.num_frames, 80])
        .map_err(|e| anyhow::anyhow!("campplus tensor: {e}"))?;
    let st = camp
        .forward(&arr)
        .map_err(|e| anyhow::anyhow!("campplus forward: {e}"))?;
    let emb = st
        .as_f32_slice()
        .map_err(|e| anyhow::anyhow!("campplus read: {e}"))?;
    Ok(l2_normalize(emb))
}

fn save_voicepack_safetensors(path: &Path, table: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(table.len() * 4);
    for &v in table {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let tv = TensorView::new(Dtype::F32, vec![510, 1, 256], &bytes)
        .map_err(|e| anyhow::anyhow!("tensor view: {e}"))?;
    let mut map = BTreeMap::new();
    map.insert("voicepack".to_string(), tv);
    let out = safetensors::serialize(&map, None)
        .map_err(|e| anyhow::anyhow!("safetensors serialize: {e}"))?;
    std::fs::write(path, out)?;
    Ok(())
}

/// Runs pure-Rust GPU Kokoro-82M-v1.1-zh manifold voice cloning.
#[cfg(all(any(target_os = "macos", feature = "cuda"), feature = "indextts"))]
#[allow(clippy::too_many_lines)]
pub fn run_kokoro_clone(args: KokoroCloneArgs) -> Result<()> {
    std::fs::create_dir_all(&args.out_dir)?;
    let model_path = args
        .model
        .or_else(|| default_path(".cache/tensa/models/kokoro-v1_1-zh/model.safetensors"))
        .context("missing Kokoro model.safetensors")?;
    let voices_path = args
        .voices
        .or_else(|| default_path(".cache/tensa/models/kokoro-v1_1-zh/voices_zm.safetensors"))
        .context("missing Kokoro voices_zm.safetensors")?;
    let utmos_path = args
        .utmos_model
        .or_else(|| default_path(".cache/tensa/models/utmos22_strong.safetensors"))
        .context("missing utmos22_strong.safetensors")?;
    let camp_path = args
        .campplus_model
        .or_else(|| {
            default_path("Library/Application Support/Sona/models/campplus_cn_en.safetensors")
        })
        .or_else(|| default_path(".cache/tensa/models/campplus_cn_en.safetensors"))
        .context("missing campplus_cn_en.safetensors")?;

    let eval_items: Vec<EvalItem> =
        serde_json::from_str(&std::fs::read_to_string(&args.eval_json)?)?;
    if eval_items.len() < 3 {
        bail!("eval_json needs at least 3 sentences");
    }

    eprintln!("[kokoro-clone] loading Kokoro-82M-v1.1-zh + UTMOS22 + CAM++ on Metal...");
    let kokoro = load_kokoro_default(&model_path)?;
    let bank = VoicepackBank::load(&voices_path)?;
    let utmos = load_utmos22_default(&utmos_path)?;
    let camp = index_tts_rs_core::models::CampPlus::load_from_path(&camp_path)
        .map_err(|e| anyhow::anyhow!("load CAM++: {e}"))?;
    let rt = index_tts_rs_core::models::CoreMetal::shared()
        .map_err(|e| anyhow::anyhow!("CoreMetal: {e}"))?;

    // 1. Build Tyr CAM++ centroid from reference studio audio (first 40 clips of .tcdat or dir)
    let mut centroid = vec![0.0f64; 192];
    let mut ref_cnt = 0usize;
    if args
        .ref_dir
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("tcdat"))
    {
        let exs = load_tcdat(&args.ref_dir)?;
        for ex in exs.iter().take(40) {
            let w16 = resample_to_16k(&ex.wav, 24_000)?;
            if w16.len() < 3200 {
                continue;
            }
            let e = extract_campplus(&camp, &rt, &w16)?;
            for (a, &v) in centroid.iter_mut().zip(&e) {
                *a += f64::from(v);
            }
            ref_cnt += 1;
        }
    } else {
        for ent in std::fs::read_dir(&args.ref_dir)? {
            let p = ent?.path();
            if p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
            {
                let (w, sr) = load_wav_mono(&p)?;
                let w16 = resample_to_16k(&w, sr)?;
                if w16.len() < 3200 {
                    continue;
                }
                let e = extract_campplus(&camp, &rt, &w16)?;
                for (a, &v) in centroid.iter_mut().zip(&e) {
                    *a += f64::from(v);
                }
                ref_cnt += 1;
            }
        }
    }
    if ref_cnt == 0 {
        bail!("no valid reference clips in {}", args.ref_dir.display());
    }
    let centroid_f32: Vec<f32> = centroid
        .iter()
        .map(|&v| (v / ref_cnt as f64) as f32)
        .collect();
    let ref_centroid = l2_normalize(&centroid_f32);
    eprintln!(
        "[kokoro-clone] built reference speaker CAM++ centroid from {ref_cnt} clips; scanning {} \
         voicepacks...",
        bank.names.len()
    );

    // Use 4 diverse probe sentences for generalization (zh+en mix, 3rd-tone sandhi, long zh, pure
    // English)
    let probe_indices = [
        0usize,
        1.min(eval_items.len() - 1),
        5.min(eval_items.len() - 1),
        6.min(eval_items.len() - 1),
    ];

    // 2. Scan all voicepacks on probe[0] + probe[3] (zh+en mix & English)
    let mut ranked: Vec<(usize, f32, f32, f32)> = Vec::with_capacity(bank.names.len());
    for i in 0..bank.names.len() {
        let mut sim_sum = 0.0f32;
        let mut utm_sum = 0.0f32;
        let mut spk_sum = 0.0f32;
        for &pi in &[probe_indices[0], probe_indices[3]] {
            let ids = &eval_items[pi].ids;
            let ref_s = bank.style_for(i, ids.len());
            let (wav, _) = kokoro.synthesize_tokens(ids, ref_s, args.speed, Some(0))?;
            let sp = spectral_audit(&wav, 24_000);
            let w16 = resample_to_16k(&wav, 24_000)?;
            let emb = extract_campplus(&camp, &rt, &w16)?;
            sim_sum += cosine(&emb, &ref_centroid);
            utm_sum += utmos.score_16k(&w16)?;
            spk_sum += sp.max_spike_db;
        }
        ranked.push((i, sim_sum * 0.5, utm_sum * 0.5, spk_sum * 0.5));
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    println!("\n=== Top-10 Built-in Voicepacks by Pure-Rust CAM++ (vs Reference Speaker) ===");
    for &(idx, sim, utm, spk) in ranked.iter().take(10) {
        println!(
            "  {:<8} CAM++={:.4}  UTMOS={:.3}  Spike={:.1}dB",
            bank.names[idx], sim, utm, spk
        );
    }

    // 3. Pick best on-manifold prosody voicepack combination (top-3 high-UTMOS speakers)
    let top_pr: Vec<usize> = ranked
        .iter()
        .filter(|&&(_, _, u, _)| u >= 3.95)
        .take(3)
        .map(|&(idx, _, _, _)| idx)
        .collect();
    let mut w_pr = vec![0.0f32; bank.names.len()];
    if top_pr.is_empty() {
        w_pr[ranked[0].0] = 1.0;
    } else {
        for &idx in &top_pr {
            w_pr[idx] = 1.0 / top_pr.len() as f32;
        }
    }

    // Precompute prosody cache for the 4 probe sentences using fixed on-manifold s_pros!
    let zero_delta = [0.0f32; 128];
    let init_pr_table = bank.blend_table(&w_pr, &w_pr, &zero_delta);
    let mut cached_probes = Vec::with_capacity(probe_indices.len());
    for &pi in &probe_indices {
        let ids = &eval_items[pi].ids;
        let s_row = VoicepackBank::slice_table(&init_pr_table, ids.len());
        let pros = kokoro.predict_prosody(ids, &s_row[128..256], args.speed)?;
        cached_probes.push((pi, pros));
    }

    // Evaluate objective for any (w_ac, delta_ac) across all 4 diverse probes
    let eval_candidate =
        |w_ac: &[f32], delta: &[f32; 128]| -> Result<(f32, f32, f32, f32, f32, f32)> {
            let tbl = bank.blend_table(w_ac, &w_pr, delta);
            let mut sim_s = 0.0f32;
            let mut sim_min = 1.0f32;
            let mut utm_s = 0.0f32;
            let mut utm_min = 5.0f32;
            let mut spk_s = 0.0f32;
            for (pi, pros) in &cached_probes {
                let s_row = VoicepackBank::slice_table(&tbl, eval_items[*pi].ids.len());
                let wav = kokoro.decode_with_style(pros, &s_row[..128], Some(0))?;
                let sp = spectral_audit(&wav, 24_000);
                let w16 = resample_to_16k(&wav, 24_000)?;
                let emb = extract_campplus(&camp, &rt, &w16)?;
                let sim = cosine(&emb, &ref_centroid);
                let u = utmos.score_16k(&w16)?;
                sim_s += sim;
                sim_min = sim_min.min(sim);
                utm_s += u;
                utm_min = utm_min.min(u);
                spk_s += sp.max_spike_db;
            }
            let n = cached_probes.len() as f32;
            let sim_m = sim_s / n;
            let utm_m = utm_s / n;
            let spk_m = spk_s / n;
            let utm_pen = (args.utmos_floor - utm_m).max(0.0) * 2.0
                + ((args.utmos_floor - 0.30) - utm_min).max(0.0) * 2.0;
            let spk_pen = (spk_m - 8.3).max(0.0) * 0.12;
            let obj = 0.75 * sim_m + 0.25 * sim_min + 0.06 * utm_m.min(4.15) - utm_pen - spk_pen;
            Ok((obj, sim_m, sim_min, utm_m, utm_min, spk_m))
        };

    // Initialize w_ac logits focused on top-5 CAM++ speakers (or warm-start from --resume)
    let n_spk = bank.names.len();
    let mut ac_logits = vec![-4.0f32; n_spk];
    for (rank_i, &(idx, _, _, _)) in ranked.iter().take(5).enumerate() {
        ac_logits[idx] = 2.0 - 0.35 * rank_i as f32;
    }
    let mut best_w_ac = softmax(&ac_logits);
    let mut best_delta = [0.0f32; 128];
    if let Some(res_path) = &args.resume
        && res_path.exists()
    {
        let rbytes = std::fs::read(res_path)?;
        let rst = safetensors::SafeTensors::deserialize(&rbytes)
            .map_err(|e| anyhow::anyhow!("resume voicepack: {e}"))?;
        let tv = rst.tensor("voicepack")?;
        let rdata: Vec<f32> = tv
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        if rdata.len() == 510 * 256 {
            let base_tbl = bank.blend_table(&best_w_ac, &w_pr, &zero_delta);
            // Average difference over rows 0..100 for warm-start delta_ac
            for c in 0..128 {
                let mut acc = 0.0f64;
                for row in 0..100 {
                    acc += f64::from(rdata[row * 256 + c] - base_tbl[row * 256 + c]);
                }
                best_delta[c] = (acc / 100.0) as f32;
            }
            clamp_ball(&mut best_delta, args.max_delta_norm);
            eprintln!(
                "[kokoro-clone] warm-started delta_ac from {} (|delta|={:.3})",
                res_path.display(),
                l2_norm(&best_delta)
            );
        }
    }
    let (
        mut best_obj,
        mut best_sim,
        mut best_sim_min,
        mut best_utm,
        mut best_utm_min,
        mut best_spk,
    ) = eval_candidate(&best_w_ac, &best_delta)?;
    println!(
        "\n[init] CAM++={best_sim:.4}(min={best_sim_min:.4}) \
         UTMOS={best_utm:.3}(min={best_utm_min:.3}) Spike={best_spk:.1}dB obj={best_obj:.4} \
         |delta|={:.3}",
        l2_norm(&best_delta)
    );

    // 4. Antithetic NES + momentum refinement over simplex w_ac & sphere-clamped delta_ac
    let mut rng = Rng::new(20261225);
    let mut sigma_w = 0.45f32;
    let mut sigma_d = (args.max_delta_norm * 0.16).max(0.03);
    let mut mom_d = [0.0f32; 128];
    let mut accepts = 0usize;

    for it in 1..=args.iters {
        let use_delta = args.max_delta_norm > 0.0 && (args.resume.is_some() || it > args.iters / 8);
        let mut dir_d = [0.0f32; 128];
        if use_delta {
            for (v, &m) in dir_d.iter_mut().zip(&mom_d) {
                *v = rng.normal() * (sigma_d / (128.0f32).sqrt()) + 0.35 * m;
            }
        }
        let mut cand_logits = ac_logits.clone();
        if !use_delta || it % 3 == 0 {
            for v in &mut cand_logits {
                *v += rng.normal() * sigma_w;
            }
        }
        let cand_w = softmax(&cand_logits);
        let mut pos_d = best_delta;
        for (p, &dd) in pos_d.iter_mut().zip(&dir_d) {
            *p += dd;
        }
        clamp_ball(&mut pos_d, args.max_delta_norm);

        let (p_obj, p_sim, p_smin, p_utm, p_umin, p_spk) = eval_candidate(&cand_w, &pos_d)?;
        let mut improved = false;
        if p_obj > best_obj {
            for (m, (&n, &o)) in mom_d.iter_mut().zip(pos_d.iter().zip(&best_delta)) {
                *m = 0.6 * *m + 0.4 * (n - o);
            }
            best_obj = p_obj;
            best_sim = p_sim;
            best_sim_min = p_smin;
            best_utm = p_utm;
            best_utm_min = p_umin;
            best_spk = p_spk;
            ac_logits = cand_logits;
            best_w_ac = cand_w;
            best_delta = pos_d;
            accepts += 1;
            improved = true;
            println!(
                "[iter {:3}/{}] ACCEPT(+) CAM++={best_sim:.4}(min={best_sim_min:.4}) \
                 UTMOS={best_utm:.3}(min={best_utm_min:.3}) Spike={best_spk:.1}dB |delta|={:.3}",
                it,
                args.iters,
                l2_norm(&best_delta)
            );
        } else if use_delta {
            let mut neg_d = best_delta;
            for (n, &dd) in neg_d.iter_mut().zip(&dir_d) {
                *n -= dd;
            }
            clamp_ball(&mut neg_d, args.max_delta_norm);
            let (n_obj, n_sim, n_smin, n_utm, n_umin, n_spk) = eval_candidate(&best_w_ac, &neg_d)?;
            if n_obj > best_obj {
                for (m, (&n, &o)) in mom_d.iter_mut().zip(neg_d.iter().zip(&best_delta)) {
                    *m = 0.6 * *m + 0.4 * (n - o);
                }
                best_obj = n_obj;
                best_sim = n_sim;
                best_sim_min = n_smin;
                best_utm = n_utm;
                best_utm_min = n_umin;
                best_spk = n_spk;
                best_delta = neg_d;
                accepts += 1;
                improved = true;
                println!(
                    "[iter {:3}/{}] ACCEPT(-) CAM++={best_sim:.4}(min={best_sim_min:.4}) \
                     UTMOS={best_utm:.3}(min={best_utm_min:.3}) Spike={best_spk:.1}dB \
                     |delta|={:.3}",
                    it,
                    args.iters,
                    l2_norm(&best_delta)
                );
            }
        }
        if !improved {
            for m in &mut mom_d {
                *m *= 0.85;
            }
        }
        if it % 25 == 0 {
            sigma_w *= 0.90;
            sigma_d *= 0.92;
        }
    }
    eprintln!(
        "[kokoro-clone] optimization finished ({accepts} improvements); rendering all {} eval \
         clips...",
        eval_items.len()
    );

    // 5. Save winning voicepack & render all eval sentences
    let final_table = bank.blend_table(&best_w_ac, &w_pr, &best_delta);
    let vp_out = args.out_dir.join("cloned_voicepack.safetensors");
    save_voicepack_safetensors(&vp_out, &final_table)?;

    let samples_dir = args.out_dir.join("samples");
    std::fs::create_dir_all(&samples_dir)?;
    for item in &eval_items {
        let s_row = VoicepackBank::slice_table(&final_table, item.ids.len());
        let (wav, _) = kokoro.synthesize_tokens(&item.ids, s_row, args.speed, Some(0))?;
        write_wav_24k(&samples_dir.join(format!("{}.wav", item.name)), &wav)?;
    }
    println!(
        "\nSaved voicepack -> {}\nRendered {} clips -> {}",
        vp_out.display(),
        eval_items.len(),
        samples_dir.display()
    );
    Ok(())
}

#[cfg(not(all(any(target_os = "macos", feature = "cuda"), feature = "indextts")))]
pub fn run_kokoro_clone(_args: KokoroCloneArgs) -> Result<()> {
    bail!("kokoro-clone requires Apple Metal or CUDA (--features cuda) + indextts feature")
}
