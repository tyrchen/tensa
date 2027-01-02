//! Shared runtime bootstrap, prompt/path validation, reference-audio encoding, and Lance packing.

use std::{
    fs,
    path::{Path, PathBuf},
};

use serde::Deserialize;
use tensa_audio_train::{
    DefaultAudioBackend, Result, Vocos24k, default_audio_device, utmos::Utmos22, verify,
};
use tensa_data::{LanceAudioDataset, LanceWriteMode, MultimodalAudioRecord};
use tensa_f5_tts::{
    F5Config, F5DiT, F5Tokenizer, LoraConfig, TARGET_SR, linear_resample, load_wav_24k_normalized,
    normalize_ref_text, vocos_mel_f5,
};
use tensa_tensor::{Device, Tensor};
use tracing::info;

use super::{ModelPaths, PackLanceArgs, invalid_arg};

pub(crate) const MAX_PROMPT_ID_BYTES: usize = 128;

#[derive(Debug, Deserialize)]
pub(crate) struct EvalPrompt {
    #[serde(alias = "name")]
    pub(crate) id: String,
    pub(crate) text: String,
}

#[derive(Debug, Deserialize)]
struct ManifestEntry {
    #[serde(alias = "name")]
    id: String,
    text: String,
    #[serde(alias = "audio_path")]
    wav: PathBuf,
}

pub(crate) struct AudioRuntime {
    pub(crate) dev: Device<DefaultAudioBackend>,
    pub(crate) tok: F5Tokenizer,
    pub(crate) f5_cfg: F5Config,
    pub(crate) vocos: Vocos24k<DefaultAudioBackend>,
    pub(crate) utmos: Option<Utmos22<DefaultAudioBackend>>,
}

pub(crate) struct EncodedRef {
    pub(crate) mel: Tensor<DefaultAudioBackend>,
    pub(crate) text: String,
    pub(crate) duration_s: f32,
    pub(crate) orig_rms: f32,
}

impl AudioRuntime {
    pub(crate) fn load(paths: &ModelPaths, utmos_path: Option<&Path>) -> Result<Self> {
        let backend = default_audio_device()?;
        let dev = Device::new(backend.clone())?;
        let tok = F5Tokenizer::load(&paths.vocab)?;
        let f5_cfg = F5Config {
            text_num_embeds: tok.vocab_size(),
            ..F5Config::default()
        };
        let vocos = Vocos24k::load_auto(&dev, &paths.vocos)?;
        let utmos = utmos_path
            .map(|p| Utmos22::<DefaultAudioBackend>::load(backend, p))
            .transpose()?;
        Ok(Self {
            dev,
            tok,
            f5_cfg,
            vocos,
            utmos,
        })
    }

    pub(crate) fn load_f5(
        &self,
        model_path: &Path,
        lora_cfg: LoraConfig,
        lora_path: Option<&Path>,
        lora_log: &str,
    ) -> Result<F5DiT<DefaultAudioBackend>> {
        let model = F5DiT::load_hf(&self.dev, model_path, self.f5_cfg.clone(), lora_cfg)?;
        if let Some(lp) = lora_path {
            model.load_lora(&self.dev, lp)?;
            info!(lora = %lp.display(), "{lora_log}");
        }
        Ok(model)
    }

    pub(crate) fn encode_ref(&self, ref_wav_path: &Path, ref_text: &str) -> Result<EncodedRef> {
        let (ref_wav, orig_rms) = load_wav_24k_normalized(ref_wav_path)?;
        let ref_t = Tensor::from_slice_f32(&self.dev, &ref_wav, [1, ref_wav.len()])?;
        let mel = vocos_mel_f5(&self.vocos, &ref_t)?;
        Ok(EncodedRef {
            mel,
            text: normalize_ref_text(ref_text),
            duration_s: ref_wav.len() as f32 / TARGET_SR as f32,
            orig_rms,
        })
    }

    pub(crate) fn score_utmos_16k(&self, wav_16k: &[f32]) -> Result<Option<f32>> {
        self.utmos
            .as_ref()
            .map(|m| m.score_16k(wav_16k))
            .transpose()
    }
}

pub(crate) fn validate_prompt_id(id: &str) -> Result<()> {
    if id.is_empty() || id.len() > MAX_PROMPT_ID_BYTES {
        return Err(invalid_arg(format!(
            "eval prompt id must be 1..={MAX_PROMPT_ID_BYTES} ASCII bytes, got len {}",
            id.len()
        )));
    }
    if !id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(invalid_arg(format!(
            "eval prompt id contains disallowed characters (allowed: [A-Za-z0-9_-]): {id:?}"
        )));
    }
    Ok(())
}

pub(crate) fn safe_eval_wav_path(out_dir: &Path, id: &str) -> Result<PathBuf> {
    validate_prompt_id(id)?;
    let canon_dir = fs::canonicalize(out_dir)?;
    let target = canon_dir.join(format!("{id}.wav"));
    if target.parent() != Some(canon_dir.as_path()) {
        return Err(invalid_arg(format!(
            "eval output path escapes target directory: {}",
            target.display()
        )));
    }
    if let Ok(meta) = fs::symlink_metadata(&target) {
        if meta.file_type().is_symlink() {
            return Err(invalid_arg(format!(
                "refusing to write eval audio through symlink: {}",
                target.display()
            )));
        }
        let canon_target = fs::canonicalize(&target)?;
        if !canon_target.starts_with(&canon_dir) {
            return Err(invalid_arg(format!(
                "eval output path escapes target directory: {}",
                canon_target.display()
            )));
        }
    }
    Ok(target)
}

pub(crate) fn load_prompts(
    text: Option<String>,
    eval_json: Option<&Path>,
) -> Result<Vec<EvalPrompt>> {
    if let Some(t) = text {
        return Ok(vec![EvalPrompt {
            id: "00_sample".to_owned(),
            text: t,
        }]);
    }
    let path = eval_json.ok_or_else(|| invalid_arg("must provide either --text or --eval-json"))?;
    let prompts: Vec<EvalPrompt> = serde_json::from_str(&fs::read_to_string(path)?)
        .map_err(|e| invalid_arg(format!("parse {}: {e}", path.display())))?;
    for p in &prompts {
        validate_prompt_id(&p.id)?;
    }
    Ok(prompts)
}

pub(crate) fn mean_and_min(values: &[f32]) -> (f32, f32) {
    let mean = values.iter().sum::<f32>() / values.len().max(1) as f32;
    let min = values.iter().copied().fold(f32::MAX, f32::min);
    (mean, min)
}

fn detect_lang(text: &str) -> &'static str {
    let has_cjk = text.chars().any(|c| ('\u{3100}'..='\u{9fff}').contains(&c));
    let has_lat = text.chars().any(|c| c.is_ascii_alphabetic());
    match (has_cjk, has_lat) {
        (true, true) => "mix",
        (true, false) => "zh",
        _ => "en",
    }
}

pub(crate) fn run_pack_lance(args: &PackLanceArgs) -> Result<()> {
    let mut entries: Vec<(String, PathBuf, String, u32)> = Vec::new();
    for (mi, mp) in args.manifest.iter().enumerate() {
        let raw = fs::read_to_string(mp)?;
        let trimmed = raw.trim();
        let parsed: Vec<ManifestEntry> = if trimmed.starts_with('[') {
            serde_json::from_str(trimmed)
                .map_err(|e| invalid_arg(format!("parse {}: {e}", mp.display())))?
        } else {
            trimmed
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| {
                    serde_json::from_str::<ManifestEntry>(l)
                        .map_err(|e| invalid_arg(format!("parse line in {}: {e}", mp.display())))
                })
                .collect::<Result<Vec<_>>>()?
        };
        let tag = mp
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("m");
        for e in parsed {
            let txt = e.text.trim().to_owned();
            if !txt.is_empty() && e.wav.exists() {
                entries.push((format!("{tag}_{mi}_{}", e.id), e.wav, txt, 0));
            }
        }
    }
    for spec in &args.extra_clip {
        let parts: Vec<&str> = spec.splitn(3, '|').collect();
        if parts.len() != 3 {
            return Err(invalid_arg(format!(
                "invalid --extra-clip '{spec}' (expected id|wav_path|text)"
            )));
        }
        entries.push((
            parts[0].trim().to_owned(),
            PathBuf::from(parts[1].trim()),
            parts[2].trim().to_owned(),
            1,
        ));
    }

    let mut records = Vec::with_capacity(entries.len());
    for (id, wav_path, text, domain) in entries {
        let (raw, sr) = verify::load_wav_mono(&wav_path)?;
        let wav_24k = linear_resample(&raw, sr, TARGET_SR);
        if wav_24k.len() <= 512 {
            continue;
        }
        records.push(MultimodalAudioRecord {
            id,
            lang: detect_lang(&text).to_owned(),
            text,
            speaker: args.speaker.clone(),
            sample_rate: TARGET_SR,
            wav_pcm16: MultimodalAudioRecord::wav_from_f32_normalized(&wav_24k),
            f0_hz: Vec::new(),
            phoneme_ids: Vec::new(),
            durations: Vec::new(),
            domain,
        });
    }
    if records.is_empty() {
        return Err(invalid_arg(
            "no valid audio-text records found to pack into Lance",
        ));
    }
    if let Some(parent) = args.out_lance.parent() {
        fs::create_dir_all(parent)?;
    }
    let uri = args.out_lance.to_string_lossy();
    LanceAudioDataset::write_records(uri.as_ref(), &records, LanceWriteMode::Overwrite)
        .map_err(|e| invalid_arg(format!("write Lance {}: {e}", args.out_lance.display())))?;
    let (zh, en, mix) = records
        .iter()
        .fold((0usize, 0, 0), |(z, e, m), r| match r.lang.as_str() {
            "zh" => (z + 1, e, m),
            "en" => (z, e + 1, m),
            "mix" => (z, e, m + 1),
            _ => (z, e, m),
        });
    info!(
        total = records.len(),
        zh,
        en,
        mix,
        out = %args.out_lance.display(),
        "Packed canonical 24 kHz Lance audio dataset"
    );
    Ok(())
}
