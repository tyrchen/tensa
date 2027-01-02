//! Declarative [`ModelFamilyPlugin`] contract and priority-ordered [`PluginRegistry`] for
//! offline checkpoint detection and host registration (`clade:RFC-176`, `clade:DES-604`).
//!
//! All plugin trait dispatch runs strictly on the cold startup / discovery / registration path.
//! Hot-path token decoding remains 100% statically monomorphized inside each family engine.
#![forbid(unsafe_code)]

use std::{fmt, path::Path, sync::Arc};

use tensa_runtime::ModelCapability;
use tensa_server::host::{CheckpointDetector, Family, HostBuilder, HostError, ModelSpec};

use crate::detectors::{
    EncoderCheckpointKind, Qwen3SpecializedKind, detect_encoder_checkpoint_with_hint,
    detect_family, detect_qwen3_specialized, family_complete, family_spec,
    is_blueprint_lm_checkpoint_with_hint, is_blueprint_vlm_checkpoint_with_hint,
    is_mla_lm_checkpoint,
};

/// Feature-independent runtime KV-cache quantization mode for `tensa serve --kv-cache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum KvCacheMode {
    /// Lossless BF16 KV cache (default).
    #[default]
    Bf16,
    /// OCP FP8 E4M3 quantized KV cache (~2x VRAM reduction).
    Fp8E4m3,
    /// Symmetric signed 8-bit integer quantized KV cache (~2x VRAM reduction).
    Int8,
    /// 4-bit Walsh-Hadamard rotated quantized KV cache (~3.2x-4x VRAM reduction).
    RotQ4,
}

impl KvCacheMode {
    /// Canonical lowercase wire / CLI identifier (`"bf16"`, `"fp8"`, `"int8"`, `"rotq4"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8E4m3 => "fp8",
            Self::Int8 => "int8",
            Self::RotQ4 => "rotq4",
        }
    }
}

impl fmt::Display for KvCacheMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for KvCacheMode {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bf16" | "16" => Ok(Self::Bf16),
            "fp8" | "fp8_e4m3" | "fp8e4m3" | "e4m3" => Ok(Self::Fp8E4m3),
            "int8" | "i8" | "q8" => Ok(Self::Int8),
            "rotq4" | "q4" | "4" => Ok(Self::RotQ4),
            other => Err(format!(
                "invalid --kv-cache `{other}`: expected `bf16`, `fp8`, `int8`, or `rotq4`"
            )),
        }
    }
}

/// Cold-path registration context passed to [`ModelFamilyPlugin::register`].
#[derive(Debug)]
pub struct PluginRegisterCtx<'a> {
    target: RegisterTarget<'a>,
}

#[derive(Debug)]
enum RegisterTarget<'a> {
    Builder(&'a mut Option<HostBuilder>),
    Specs(&'a mut Vec<ModelSpec>),
}

impl<'a> PluginRegisterCtx<'a> {
    /// Creates a registration context appending validated specs directly into a [`HostBuilder`].
    #[must_use]
    pub fn for_builder(builder: &'a mut Option<HostBuilder>) -> Self {
        Self {
            target: RegisterTarget::Builder(builder),
        }
    }

    /// Creates a registration context collecting validated specs into a [`Vec<ModelSpec>`].
    #[must_use]
    pub fn for_specs(specs: &'a mut Vec<ModelSpec>) -> Self {
        Self {
            target: RegisterTarget::Specs(specs),
        }
    }

    /// Appends `spec` to the underlying target builder or collection.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::InvalidConfiguration`] if a builder slot was already consumed.
    pub fn register_spec(&mut self, spec: ModelSpec) -> Result<(), HostError> {
        match &mut self.target {
            RegisterTarget::Builder(slot) => {
                let builder = slot.take().ok_or_else(|| {
                    HostError::InvalidConfiguration(
                        "PluginRegisterCtx host builder slot was empty".to_owned(),
                    )
                })?;
                **slot = Some(builder.register(spec));
                Ok(())
            }
            RegisterTarget::Specs(vec) => {
                vec.push(spec);
                Ok(())
            }
        }
    }
}

/// Declarative cold-path plugin unifying offline checkpoint detection and host registration
/// for one model family.
pub trait ModelFamilyPlugin: fmt::Debug + Send + Sync + 'static {
    /// Unique canonical family slug (e.g. `"mla-lm"`, `"gemma4"`, `"nemotron"`, `"z-image"`).
    fn family_id(&self) -> &'static str;

    /// Capabilities exposed by checkpoints belonging to this family.
    fn capabilities(&self) -> &'static [ModelCapability];

    /// Inspects `dir` synchronously without loading weight payloads, returning `Some(ModelSpec)`
    /// registered under `canonical_id` when `dir` is a valid, complete checkpoint for this family.
    fn detect(&self, canonical_id: &str, dir: &Path) -> Option<ModelSpec>;

    /// Variant of [`Self::detect`] accepting a separate `hint_name` (such as a Hugging Face repo
    /// name or directory basename) while constructing the resulting [`ModelSpec`] under
    /// `canonical_id` (used by `tensa serve --model <repo_or_path>=<alias>`).
    fn detect_with_hint(
        &self,
        canonical_id: &str,
        hint_name: &str,
        dir: &Path,
    ) -> Option<ModelSpec> {
        let _ = hint_name;
        self.detect(canonical_id, dir)
    }

    /// Validates `spec` and registers it into `ctx`.
    ///
    /// # Errors
    ///
    /// Returns [`HostError`] if validation or registration fails.
    fn register(&self, spec: &ModelSpec, ctx: &mut PluginRegisterCtx<'_>) -> Result<(), HostError> {
        spec.validate()?;
        ctx.register_spec(spec.clone())
    }
}

/// Priority-ordered registry of [`ModelFamilyPlugin`] implementations used for offline checkpoint
/// detection, `HfCache` scanning, and `tensa serve --model` dispatch.
#[derive(Debug, Default, Clone)]
pub struct PluginRegistry {
    plugins: Vec<Arc<dyn ModelFamilyPlugin>>,
}

impl PluginRegistry {
    /// Creates an empty [`PluginRegistry`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            plugins: Vec::new(),
        }
    }

    /// Appends `plugin` at the end of the priority list.
    pub fn register_plugin(&mut self, plugin: Arc<dyn ModelFamilyPlugin>) -> &mut Self {
        self.plugins.push(plugin);
        self
    }

    /// Builder-style variant of [`Self::register_plugin`].
    #[must_use]
    pub fn with_plugin(mut self, plugin: Arc<dyn ModelFamilyPlugin>) -> Self {
        self.plugins.push(plugin);
        self
    }

    /// Returns all registered plugins in priority order.
    #[must_use]
    pub fn plugins(&self) -> &[Arc<dyn ModelFamilyPlugin>] {
        &self.plugins
    }

    /// Looks up a registered plugin by [`ModelFamilyPlugin::family_id`].
    #[must_use]
    pub fn find_by_family(&self, family_id: &str) -> Option<&Arc<dyn ModelFamilyPlugin>> {
        self.plugins.iter().find(|p| p.family_id() == family_id)
    }

    /// Runs offline checkpoint detection in priority order using `canonical_id` as both the
    /// resulting model ID and detection hint.
    #[must_use]
    pub fn detect(&self, canonical_id: &str, dir: &Path) -> Option<ModelSpec> {
        self.plugins
            .iter()
            .find_map(|plugin| plugin.detect(canonical_id, dir))
    }

    /// Runs offline checkpoint detection in priority order using `hint_name` for name-based
    /// disambiguation while registering the detected [`ModelSpec`] under `canonical_id`.
    #[must_use]
    pub fn detect_with_hint(
        &self,
        canonical_id: &str,
        hint_name: &str,
        dir: &Path,
    ) -> Option<ModelSpec> {
        self.detect_with_plugin(canonical_id, hint_name, dir)
            .map(|(_, spec)| spec)
    }

    /// Like [`Self::detect_with_hint`], also returning the matching [`ModelFamilyPlugin`].
    #[must_use]
    pub fn detect_with_plugin(
        &self,
        canonical_id: &str,
        hint_name: &str,
        dir: &Path,
    ) -> Option<(&Arc<dyn ModelFamilyPlugin>, ModelSpec)> {
        self.plugins.iter().find_map(|plugin| {
            plugin
                .detect_with_hint(canonical_id, hint_name, dir)
                .map(|spec| (plugin, spec))
        })
    }

    /// Validates and registers `spec` into `ctx`, dispatching through the matching
    /// [`ModelFamilyPlugin`] when registered or falling back to standard [`ModelSpec::validate`].
    ///
    /// # Errors
    ///
    /// Propagates validation or registration errors.
    pub fn register(
        &self,
        spec: &ModelSpec,
        ctx: &mut PluginRegisterCtx<'_>,
    ) -> Result<(), HostError> {
        if let Some(family) = spec.family()
            && let Some(plugin) = self.find_by_family(family)
        {
            return plugin.register(spec, ctx);
        }
        spec.validate()?;
        ctx.register_spec(spec.clone())
    }

    /// Convenience helper validating and registering `spec` directly into a [`HostBuilder`].
    ///
    /// # Errors
    ///
    /// Propagates validation or registration errors.
    pub fn register_into_builder(
        &self,
        builder: HostBuilder,
        spec: &ModelSpec,
    ) -> Result<HostBuilder, HostError> {
        let mut slot = Some(builder);
        {
            let mut ctx = PluginRegisterCtx::for_builder(&mut slot);
            self.register(spec, &mut ctx)?;
        }
        slot.ok_or_else(|| {
            HostError::InvalidConfiguration("host builder missing after registration".to_owned())
        })
    }

    /// Adapts every registered plugin into a [`CheckpointDetector`] for
    /// [`tensa_server::host::HfCache`].
    #[must_use]
    pub fn to_detectors(&self) -> Vec<Arc<dyn CheckpointDetector>> {
        self.plugins
            .iter()
            .map(|plugin| {
                Arc::new(PluginCheckpointDetector {
                    plugin: Arc::clone(plugin),
                }) as Arc<dyn CheckpointDetector>
            })
            .collect()
    }
}

#[derive(Debug)]
struct PluginCheckpointDetector {
    plugin: Arc<dyn ModelFamilyPlugin>,
}

impl CheckpointDetector for PluginCheckpointDetector {
    fn family_slug(&self) -> &'static str {
        self.plugin.family_id()
    }

    fn detect(&self, canonical_id: &str, dir: &Path) -> Option<ModelSpec> {
        self.plugin.detect(canonical_id, dir)
    }
}

/// Built-in plugin backed by [`Family`] metadata and checkpoint completeness rules.
#[derive(Debug, Clone, Copy)]
struct BuiltinFamilyPlugin {
    family: Family,
    capabilities: &'static [ModelCapability],
}

impl ModelFamilyPlugin for BuiltinFamilyPlugin {
    fn family_id(&self) -> &'static str {
        self.family.slug()
    }

    fn capabilities(&self) -> &'static [ModelCapability] {
        self.capabilities
    }

    fn detect(&self, canonical_id: &str, dir: &Path) -> Option<ModelSpec> {
        self.detect_with_hint(canonical_id, canonical_id, dir)
    }

    fn detect_with_hint(
        &self,
        canonical_id: &str,
        hint_name: &str,
        dir: &Path,
    ) -> Option<ModelSpec> {
        let detected =
            detect_family(hint_name, dir).or_else(|| detect_family(canonical_id, dir))?;
        if detected != self.family || !family_complete(self.family, dir) {
            return None;
        }
        family_spec(self.family, canonical_id, dir)
    }
}

/// Built-in plugin for declarative Blueprint VLM checkpoints (`qwen2_5_vl`, `qwen2_vl`,
/// `qwen3_vl`, `pixtral`, `mistral3`, `llava_next`, `gemma3` vision, and `SigLIP2` +
/// `DecoderBlueprint` multimodal models).
#[derive(Debug, Clone, Copy, Default)]
pub struct BlueprintVlmPlugin {
    kv_mode: Option<KvCacheMode>,
}

impl BlueprintVlmPlugin {
    /// Creates a [`BlueprintVlmPlugin`] using the configured default KV cache mode.
    #[must_use]
    pub const fn new() -> Self {
        Self { kv_mode: None }
    }

    /// Configures an explicit [`KvCacheMode`] (`bf16`, `fp8`, `int8`, `rotq4`).
    #[must_use]
    pub const fn with_kv_mode(mut self, kv_mode: KvCacheMode) -> Self {
        self.kv_mode = Some(kv_mode);
        self
    }
}

impl ModelFamilyPlugin for BlueprintVlmPlugin {
    fn family_id(&self) -> &'static str {
        "blueprint-vlm"
    }

    fn capabilities(&self) -> &'static [ModelCapability] {
        &[ModelCapability::Chat]
    }

    fn detect(&self, canonical_id: &str, dir: &Path) -> Option<ModelSpec> {
        self.detect_with_hint(canonical_id, canonical_id, dir)
    }

    fn detect_with_hint(
        &self,
        canonical_id: &str,
        hint_name: &str,
        dir: &Path,
    ) -> Option<ModelSpec> {
        if !is_blueprint_vlm_checkpoint_with_hint(hint_name, dir)
            && !is_blueprint_vlm_checkpoint_with_hint(canonical_id, dir)
        {
            return None;
        }
        let _ = (canonical_id, dir, self.kv_mode);
        #[cfg(feature = "blueprint")]
        {
            let kv = self
                .kv_mode
                .map(crate::blueprint_lm::to_kv_quant_mode)
                .unwrap_or_else(crate::blueprint_lm::default_kv_quant_mode);
            Some(
                crate::blueprint_lm::BlueprintVlm::new(canonical_id, dir)
                    .kv_mode(kv)
                    .into(),
            )
        }
        #[cfg(not(feature = "blueprint"))]
        {
            None
        }
    }
}

/// Built-in plugin for declarative Blueprint LM checkpoints (`llama`, `mistral`, `qwen2`,
/// `qwen3`, `qwen3_moe`, `mixtral`, `glm4`, `chatglm`, `gemma2`, `gemma3`, and supported GGUF
/// architectures).
#[derive(Debug, Clone, Copy, Default)]
pub struct BlueprintLmPlugin {
    kv_mode: Option<KvCacheMode>,
}

impl BlueprintLmPlugin {
    /// Creates a [`BlueprintLmPlugin`] using the configured default KV cache mode.
    #[must_use]
    pub const fn new() -> Self {
        Self { kv_mode: None }
    }

    /// Configures an explicit [`KvCacheMode`] (`bf16`, `fp8`, `int8`, `rotq4`).
    #[must_use]
    pub const fn with_kv_mode(mut self, kv_mode: KvCacheMode) -> Self {
        self.kv_mode = Some(kv_mode);
        self
    }
}

impl ModelFamilyPlugin for BlueprintLmPlugin {
    fn family_id(&self) -> &'static str {
        "blueprint-lm"
    }

    fn capabilities(&self) -> &'static [ModelCapability] {
        &[ModelCapability::Chat]
    }

    fn detect(&self, canonical_id: &str, dir: &Path) -> Option<ModelSpec> {
        self.detect_with_hint(canonical_id, canonical_id, dir)
    }

    fn detect_with_hint(
        &self,
        canonical_id: &str,
        hint_name: &str,
        dir: &Path,
    ) -> Option<ModelSpec> {
        if !is_blueprint_lm_checkpoint_with_hint(hint_name, dir)
            && !is_blueprint_lm_checkpoint_with_hint(canonical_id, dir)
        {
            return None;
        }
        let _ = (canonical_id, dir, self.kv_mode);
        #[cfg(feature = "blueprint")]
        {
            let kv = self
                .kv_mode
                .map(crate::blueprint_lm::to_kv_quant_mode)
                .unwrap_or_else(crate::blueprint_lm::default_kv_quant_mode);
            Some(crate::blueprint_lm::kv_mode::BlueprintLmWithKv::new(canonical_id, dir, kv).into())
        }
        #[cfg(not(feature = "blueprint"))]
        {
            None
        }
    }
}

/// Built-in plugin for declarative Bi-Encoder Embedding checkpoints (`BAAI/bge-m3`,
/// `xlm-roberta`, `roberta`, `bert`, `modernbert` -> `POST /v1/embeddings`).
#[derive(Debug, Clone, Copy, Default)]
pub struct BiEncoderEmbedPlugin;

impl ModelFamilyPlugin for BiEncoderEmbedPlugin {
    fn family_id(&self) -> &'static str {
        "bi-encoder"
    }

    fn capabilities(&self) -> &'static [ModelCapability] {
        &[ModelCapability::Embed]
    }

    fn detect(&self, canonical_id: &str, dir: &Path) -> Option<ModelSpec> {
        self.detect_with_hint(canonical_id, canonical_id, dir)
    }

    fn detect_with_hint(
        &self,
        canonical_id: &str,
        hint_name: &str,
        dir: &Path,
    ) -> Option<ModelSpec> {
        if detect_encoder_checkpoint_with_hint(canonical_id, hint_name, dir)
            != Some(EncoderCheckpointKind::BiEncoderEmbed)
        {
            return None;
        }
        let _ = (canonical_id, dir);
        #[cfg(feature = "embed")]
        {
            Some(crate::BiEncoderEmbed::new(canonical_id, dir).into())
        }
        #[cfg(not(feature = "embed"))]
        {
            None
        }
    }
}

/// Built-in plugin for declarative Cross-Encoder Rerank checkpoints (`BAAI/bge-reranker-v2-m3`,
/// `xlm-roberta`, `roberta`, `bert`, `modernbert` `*ForSequenceClassification` ->
/// `POST /v1/rerank`).
#[derive(Debug, Clone, Copy, Default)]
pub struct CrossEncoderRerankPlugin;

impl ModelFamilyPlugin for CrossEncoderRerankPlugin {
    fn family_id(&self) -> &'static str {
        "cross-encoder-rerank"
    }

    fn capabilities(&self) -> &'static [ModelCapability] {
        &[ModelCapability::Embed]
    }

    fn detect(&self, canonical_id: &str, dir: &Path) -> Option<ModelSpec> {
        self.detect_with_hint(canonical_id, canonical_id, dir)
    }

    fn detect_with_hint(
        &self,
        canonical_id: &str,
        hint_name: &str,
        dir: &Path,
    ) -> Option<ModelSpec> {
        if detect_encoder_checkpoint_with_hint(canonical_id, hint_name, dir)
            != Some(EncoderCheckpointKind::CrossEncoderRerank)
        {
            return None;
        }
        let _ = (canonical_id, dir);
        #[cfg(feature = "rerank")]
        {
            Some(crate::CrossEncoderRerank::new(canonical_id, dir).into())
        }
        #[cfg(not(feature = "rerank"))]
        {
            None
        }
    }
}

/// Built-in plugin for DeepSeek-V2 / DeepSeek-V3 / Moonlight absorbed MLA + DeepSeekMoE models.
#[derive(Debug, Clone, Copy, Default)]
pub struct MlaLmPlugin;

impl ModelFamilyPlugin for MlaLmPlugin {
    fn family_id(&self) -> &'static str {
        "mla-lm"
    }

    fn capabilities(&self) -> &'static [ModelCapability] {
        &[ModelCapability::Chat]
    }

    fn detect(&self, canonical_id: &str, dir: &Path) -> Option<ModelSpec> {
        if !is_mla_lm_checkpoint(dir) {
            return None;
        }
        let _ = canonical_id;
        #[cfg(feature = "mla")]
        {
            Some(crate::MlaLm::new(canonical_id, dir).into())
        }
        #[cfg(not(feature = "mla"))]
        {
            None
        }
    }
}

/// Built-in plugin for `Tongyi-MAI/Z-Image-Turbo` (6B S3-DiT) image generation checkpoints.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZImagePlugin;

impl ModelFamilyPlugin for ZImagePlugin {
    fn family_id(&self) -> &'static str {
        "z-image"
    }

    fn capabilities(&self) -> &'static [ModelCapability] {
        &[ModelCapability::Image]
    }

    fn detect(&self, canonical_id: &str, dir: &Path) -> Option<ModelSpec> {
        let _ = (canonical_id, dir);
        #[cfg(feature = "image")]
        {
            if !crate::image::is_z_image_dir(dir) {
                return None;
            }
            Some(crate::ZImage::new(canonical_id, dir).into())
        }
        #[cfg(not(feature = "image"))]
        {
            None
        }
    }
}

/// Built-in plugin for specialized `Qwen3-Embedding-*` and `Qwen3-Reranker-*` checkpoints
/// (evaluated before generic `CausalLm`).
#[derive(Debug, Clone, Copy)]
struct Qwen3SpecializedPlugin {
    kind: Qwen3SpecializedKind,
}

impl ModelFamilyPlugin for Qwen3SpecializedPlugin {
    fn family_id(&self) -> &'static str {
        match self.kind {
            Qwen3SpecializedKind::Embedding => "qwen3-embedding",
            Qwen3SpecializedKind::Reranker => "qwen3-reranker",
        }
    }

    fn capabilities(&self) -> &'static [ModelCapability] {
        &[ModelCapability::Embed]
    }

    fn detect(&self, canonical_id: &str, dir: &Path) -> Option<ModelSpec> {
        self.detect_with_hint(canonical_id, canonical_id, dir)
    }

    fn detect_with_hint(
        &self,
        canonical_id: &str,
        hint_name: &str,
        dir: &Path,
    ) -> Option<ModelSpec> {
        let matched = detect_qwen3_specialized(hint_name, dir) == Some(self.kind)
            || detect_qwen3_specialized(canonical_id, dir) == Some(self.kind);
        if !matched {
            return None;
        }
        let _ = (canonical_id, dir);
        match self.kind {
            Qwen3SpecializedKind::Embedding => {
                #[cfg(all(feature = "embed", feature = "rerank"))]
                {
                    Some(
                        crate::detectors::Qwen3SpecializedAdapter::new(
                            canonical_id,
                            dir,
                            self.kind,
                        )
                        .into(),
                    )
                }
                #[cfg(not(all(feature = "embed", feature = "rerank")))]
                {
                    None
                }
            }
            Qwen3SpecializedKind::Reranker => {
                #[cfg(feature = "rerank")]
                {
                    Some(
                        crate::detectors::Qwen3SpecializedAdapter::new(
                            canonical_id,
                            dir,
                            self.kind,
                        )
                        .into(),
                    )
                }
                #[cfg(not(feature = "rerank"))]
                {
                    None
                }
            }
        }
    }
}

const CAP_CHAT: &[ModelCapability] = &[ModelCapability::Chat];
const CAP_ASR: &[ModelCapability] = &[ModelCapability::Asr];
const CAP_TTS: &[ModelCapability] = &[ModelCapability::Tts];
const CAP_MUSIC: &[ModelCapability] = &[ModelCapability::Music];
const CAP_VIDEO: &[ModelCapability] = &[ModelCapability::Video];
const CAP_IMAGE: &[ModelCapability] = &[ModelCapability::Image];
const CAP_SVG: &[ModelCapability] = &[ModelCapability::Svg];
const CAP_TURN: &[ModelCapability] = &[ModelCapability::TurnDetection];
const CAP_REALTIME: &[ModelCapability] = &[ModelCapability::Chat, ModelCapability::Realtime];
const CAP_DECIDE: &[ModelCapability] = &[ModelCapability::Decide];
const CAP_EMBED: &[ModelCapability] = &[ModelCapability::Embed];

/// Returns the priority-ordered [`PluginRegistry`] containing every built-in model family plugin.
#[must_use]
pub fn builtin_registry() -> PluginRegistry {
    builtin_registry_inner(None)
}

/// Returns the priority-ordered [`PluginRegistry`] with an explicit runtime [`KvCacheMode`]
/// forwarded into [`BlueprintLmPlugin`] and [`BlueprintVlmPlugin`].
#[must_use]
pub fn builtin_registry_with_kv_mode(kv_mode: KvCacheMode) -> PluginRegistry {
    builtin_registry_inner(Some(kv_mode))
}

fn builtin_registry_inner(kv_mode: Option<KvCacheMode>) -> PluginRegistry {
    let mut registry = PluginRegistry::new();

    for (family, capabilities) in [
        (Family::Gemma4, CAP_CHAT),
        (Family::Inkling2, CAP_CHAT),
        (Family::Nemotron, CAP_CHAT),
    ] {
        registry.register_plugin(Arc::new(BuiltinFamilyPlugin {
            family,
            capabilities,
        }));
    }

    // Absorbed MLA + DeepSeekMoE (`deepseek_v2`, `deepseek_v3`, `moonlight`, GGUF `deepseek2`).
    registry.register_plugin(Arc::new(MlaLmPlugin));

    for (family, capabilities) in [
        (Family::Qwen4, CAP_CHAT),
        (Family::CohereAsr, CAP_ASR),
        (Family::VoxCpm, CAP_TTS),
        (Family::IndexTts, CAP_TTS),
        (Family::CosyVoice3, CAP_TTS),
        (Family::F5Tts, CAP_TTS),
        (Family::AceMusic, CAP_MUSIC),
        (Family::GroovaMusic, CAP_MUSIC),
        (Family::Ltx, CAP_VIDEO),
        (Family::Wan, CAP_VIDEO),
        (Family::MovieRoll, CAP_VIDEO),
    ] {
        registry.register_plugin(Arc::new(BuiltinFamilyPlugin {
            family,
            capabilities,
        }));
    }

    // S3-DiT Z-Image-Turbo evaluated ahead of FLUX.1-schnell and generic transformer configs.
    registry.register_plugin(Arc::new(ZImagePlugin));

    for (family, capabilities) in [
        (Family::FluxSchnell, CAP_IMAGE),
        (Family::UnlimitedSvg, CAP_SVG),
        (Family::FishAtd, CAP_TURN),
        (Family::FishThinker, CAP_CHAT),
        (Family::Llada3Live, CAP_REALTIME),
        (Family::StrandsDecider, CAP_DECIDE),
        (Family::EmbeddingGemma2, CAP_EMBED),
    ] {
        registry.register_plugin(Arc::new(BuiltinFamilyPlugin {
            family,
            capabilities,
        }));
    }

    // Specialized Qwen3 Embedding / Reranker before generic encoder & decoder catch-alls.
    registry.register_plugin(Arc::new(Qwen3SpecializedPlugin {
        kind: Qwen3SpecializedKind::Embedding,
    }));
    registry.register_plugin(Arc::new(Qwen3SpecializedPlugin {
        kind: Qwen3SpecializedKind::Reranker,
    }));

    // Declarative bidirectional encoders (`bge-reranker-v2-m3` before `bge-m3` / `modernbert`).
    registry.register_plugin(Arc::new(CrossEncoderRerankPlugin));
    registry.register_plugin(Arc::new(BiEncoderEmbedPlugin));

    // Declarative Blueprint VLM (`qwen2_5_vl`, `qwen2_vl`, `qwen3_vl`, `pixtral`, `mistral3`,
    // `llava_next`, `gemma3` vision, `SigLIP2` + `DecoderBlueprint`) evaluated ahead of text-only
    // Blueprint LM and generic CausalLm fallback, while preserving specialized flagship precedence.
    let vlm_plugin = match kv_mode {
        Some(m) => BlueprintVlmPlugin::new().with_kv_mode(m),
        None => BlueprintVlmPlugin::new(),
    };
    registry.register_plugin(Arc::new(vlm_plugin));

    // Declarative Blueprint LM (`llama`, `mistral`, `qwen2`, `qwen3`, `qwen3_moe`, `mixtral`,
    // `glm4`, `chatglm`, `gemma2`, `gemma3`, and matching GGUF architectures) ahead of generic
    // CausalLm fallback.
    let lm_plugin = match kv_mode {
        Some(m) => BlueprintLmPlugin::new().with_kv_mode(m),
        None => BlueprintLmPlugin::new(),
    };
    registry.register_plugin(Arc::new(lm_plugin));

    registry.register_plugin(Arc::new(BuiltinFamilyPlugin {
        family: Family::CausalLm,
        capabilities: CAP_CHAT,
    }));

    registry
}
