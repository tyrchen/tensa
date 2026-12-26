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
    CohereAsr { precision: AsrPrecision = AsrPrecision::Bf16, lora: Option<PathBuf> = None }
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
    VoxCpm { lora: Option<PathBuf> = None, repo: Option<String> = None }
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
    IndexTts { voices_dir: Option<PathBuf> = None }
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
    CosyVoice3 { voices_dir: Option<PathBuf> = None }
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
