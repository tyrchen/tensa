//! Speech recognition and synthesis adapters.

use tensa_runtime::ModelCapability;

use super::*;

#[cfg(feature = "asr")]
/// Cohere recognition weight precision.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum AsrPrecision {
    /// Native BF16.
    #[default]
    Bf16,
    /// Eight-bit affine quantization.
    Q8,
    /// Four-bit affine quantization.
    Q4,
}

#[cfg(feature = "asr")]
checkpoint! {
    /// Cohere Transcribe 2 recognition.
    CohereAsr { precision: AsrPrecision = AsrPrecision::Bf16, lora: Option<PathBuf> = None } family "cohere-asr"
}

#[cfg(feature = "asr")]
impl CohereAsr {
    /// Chooses the recognition weight precision.
    pub fn precision(mut self, precision: AsrPrecision) -> Self {
        self.precision = precision;
        self
    }
    /// Attaches a local recognition adapter.
    pub fn lora(mut self, path: impl Into<PathBuf>) -> Self {
        self.lora = Some(path.into());
        self
    }

    fn check(&self) -> Result<(), HostError> {
        self.source
            .validate_weights(&["config.json", "tokenizer.json"])?;
        if self.lora.as_ref().is_some_and(|p| !p.is_dir()) {
            return Err(self.source.invalid("missing LoRA directory"));
        }
        Ok(())
    }

    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let precision = match self.precision {
            AsrPrecision::Bf16 => tensa_cohere_asr::engine::Precision::Bf16,
            AsrPrecision::Q8 => tensa_cohere_asr::engine::Precision::Q8,
            AsrPrecision::Q4 => tensa_cohere_asr::engine::Precision::Q4,
        };
        let mib = if self
            .source
            .dir
            .to_string_lossy()
            .contains("cohere-transcribe-2.0-nano")
        {
            1200
        } else {
            4200
        };
        let loader = crate::asr::CohereAsrLoader::new(ctx.backend.device(), precision)
            .with_lora_dir(self.lora.clone());
        let mut reg =
            self.source
                .register(ctx, "cohere-asr", ModelCapability::Asr, mib << 20, loader)?;
        reg.v1_router = managed::mount_once(ctx, "asr", crate::asr::build_asr_v1_router);
        Ok(reg)
    }
}

#[cfg(feature = "tts")]
checkpoint! {
    /// VoxCPM2 speech synthesis and voice cloning.
    VoxCpm { lora: Option<PathBuf> = None, repo: Option<String> = None } family "voxcpm"
}

#[cfg(feature = "tts")]
impl VoxCpm {
    /// Attaches a local LoRA file or directory.
    pub fn lora(mut self, path: impl Into<PathBuf>) -> Self {
        self.lora = Some(path.into());
        self
    }

    /// Preserves the daemon's shorthand and optional cache resolution.
    #[doc(hidden)]
    pub fn for_serve(id: impl Into<String>, spec: String, cached: Option<PathBuf>) -> Self {
        let mut model = Self::new(id, cached.unwrap_or_default());
        model.repo = Some(spec);
        model
    }

    fn check(&self) -> Result<(), HostError> {
        self.source
            .validate_weights(&["config.json", "tokenizer.json"])?;
        if self.lora.as_ref().is_some_and(|p| !p.exists()) {
            return Err(self.source.invalid("missing LoRA path"));
        }
        Ok(())
    }

    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let mut source = self.source.clone();
        // An absolute local path cannot be interpreted as a precision shorthand or repo ID.
        if ctx.mode == RegistrationMode::Explicit {
            source.dir = source.dir.canonicalize().map_err(|e| source.invalid(e))?;
            if source.dir.to_str().is_none() {
                return Err(source.invalid("VoxCPM requires a UTF-8 path"));
            }
        }
        let spec = self
            .repo
            .clone()
            .unwrap_or_else(|| source.dir.display().to_string());
        let mib = if spec.contains("4bit") {
            900
        } else if spec.contains("bf16") {
            2400
        } else {
            1400
        };
        let loader = crate::tts::VoxCpmLoader::new(ctx.backend.device(), spec, self.lora.clone());
        let mut reg = source.register(ctx, "voxcpm", ModelCapability::Tts, mib << 20, loader)?;
        reg.v1_router = managed::mount_once(ctx, "tts", crate::tts::build_tts_v1_router);
        Ok(reg)
    }
}

#[cfg(feature = "indextts")]
checkpoint! {
    /// IndexTTS-2.5 expressive speech synthesis.
    IndexTts { voices_dir: Option<PathBuf> = None } family "index-tts"
}

#[cfg(feature = "indextts")]
impl IndexTts {
    /// Sets the local voice library.
    pub fn voices_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.voices_dir = Some(dir.into());
        self
    }
    fn check(&self) -> Result<(), HostError> {
        self.source
            .validate(&tensa_index_tts::core::models::REQUIRED_MODEL_FILES)
    }
    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let loader = crate::indextts::IndexTtsLoader::new(
            ctx.backend.device(),
            self.source.dir.clone(),
            self.voices_dir.clone(),
        );
        let mut reg =
            self.source
                .register(ctx, "index-tts", ModelCapability::Tts, 2200 << 20, loader)?;
        reg.v1_router = managed::mount_once(ctx, "tts", crate::tts::build_tts_v1_router);
        Ok(reg)
    }
}

#[cfg(feature = "cosyvoice3")]
checkpoint! {
    /// Fun-CosyVoice 3.0 low-latency 24 kHz TTS and bi-streaming synthesis (`clade:DES-526`).
    CosyVoice3 { voices_dir: Option<PathBuf> = None } family "cosyvoice3"
}

#[cfg(feature = "cosyvoice3")]
impl CosyVoice3 {
    /// Sets the local `.cv3_voice` voice profile cache directory.
    pub fn voices_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.voices_dir = Some(dir.into());
        self
    }

    fn check(&self) -> Result<(), HostError> {
        self.source.validate(&["config.json", "tokenizer.json"])?;
        let has_canonical = self.source.dir.join("llm.safetensors").is_file()
            && self.source.dir.join("flow.safetensors").is_file()
            && self.source.dir.join("hift.safetensors").is_file()
            && self.source.dir.join("campplus.safetensors").is_file()
            && self
                .source
                .dir
                .join("speech_tokenizer_v3.safetensors")
                .is_file();
        let has_mlx = self.source.dir.join("model.safetensors").is_file();
        if !has_canonical && !has_mlx {
            return Err(self.source.invalid(
                "CosyVoice3 directory must contain either canonical \
                 llm/flow/hift/campplus/speech_tokenizer_v3 safetensors or model.safetensors",
            ));
        }
        Ok(())
    }

    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let dir_str = self.source.dir.to_string_lossy();
        let mib = if dir_str.contains("4bit") {
            850
        } else if dir_str.contains("8bit") {
            1200
        } else {
            1800
        };
        let loader = crate::cosyvoice3::CosyVoice3Loader::new(
            ctx.backend.device(),
            self.source.dir.clone(),
            self.voices_dir.clone(),
        );
        let mut reg =
            self.source
                .register(ctx, "cosyvoice3", ModelCapability::Tts, mib << 20, loader)?;
        reg.v1_router = managed::mount_once(ctx, "tts", crate::tts::build_tts_v1_router);
        Ok(reg)
    }
}

#[cfg(feature = "f5tts")]
checkpoint! {
    /// F5-TTS v1 Base + Vocos24k speech synthesis with hot-swappable LoRA voice profiles.
    F5Tts {
        vocos_path: Option<PathBuf> = None,
        lora: Option<PathBuf> = None,
        lora_rank: usize = 16,
        lora_alpha: f32 = 32.0,
        voices_dir: Option<PathBuf> = None,
    } family "f5-tts"
}

#[cfg(feature = "f5tts")]
impl F5Tts {
    /// Sets an explicit companion `Vocos-mel-24khz` checkpoint path.
    pub fn vocos_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.vocos_path = Some(path.into());
        self
    }
    /// Sets an optional default LoRA `.safetensors` adapter path.
    pub fn lora(mut self, path: impl Into<PathBuf>) -> Self {
        self.lora = Some(path.into());
        self
    }
    /// Sets LoRA rank and alpha scaling for the default startup adapter.
    pub const fn lora_config(mut self, rank: usize, alpha: f32) -> Self {
        self.lora_rank = rank;
        self.lora_alpha = alpha;
        self
    }
    /// Overrides the local F5-TTS voice library directory.
    pub fn voices_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.voices_dir = Some(dir.into());
        self
    }
    fn check(&self) -> Result<(), HostError> {
        self.source.validate(&[])?;
        if crate::f5tts::resolve_f5_checkpoint_files(&self.source.dir).is_none() {
            return Err(self
                .source
                .invalid("missing model_1250000.safetensors or vocab.txt"));
        }
        if crate::f5tts::resolve_vocos_file(self.vocos_path.as_deref()).is_none() {
            return Err(self
                .source
                .invalid("missing companion Vocos24k model.safetensors"));
        }
        if let Some(ref lp) = self.lora
            && !lp.is_file()
        {
            return Err(self.source.invalid("missing F5-TTS LoRA safetensors file"));
        }
        Ok(())
    }
    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let default_lora = self
            .lora
            .clone()
            .map(|p| (p, self.lora_rank, self.lora_alpha));
        let voices_dir = self
            .voices_dir
            .clone()
            .unwrap_or_else(tensa_f5_tts::F5VoiceStore::default_dir);
        ctx.server_state
            .insert_extension(crate::f5tts::F5VoiceStoreConfig(voices_dir.clone()));
        let loader = crate::f5tts::F5TtsLoader::new(
            ctx.backend.device(),
            self.source.dir.clone(),
            self.vocos_path.clone(),
            default_lora,
            Some(voices_dir),
        );
        let mut reg =
            self.source
                .register(ctx, "f5-tts", ModelCapability::Tts, 900 << 20, loader)?;
        reg.v1_router = managed::mount_once(ctx, "tts", crate::tts::build_tts_v1_router);
        // Allow up to 200 MiB JSON payloads for uploading F5-TTS LoRA safetensors + reference WAVs.
        reg.max_body_bytes = Some(200 * 1024 * 1024);
        Ok(reg)
    }
}
