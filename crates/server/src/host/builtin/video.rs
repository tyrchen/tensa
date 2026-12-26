//! Explicit LTX and Wan checkpoint registration.

use ltx_pipeline::{
    ResidencyPolicy,
    models::{DIT_DISTILLED_REL, GEMMA_REL, VIDEO_VAE_CONV_REL},
};
use tensa_runtime::ModelCapability;
use wan_core::WanVariant as Variant;
use wan_pipeline::WanModelRegistry;

use super::*;
use crate::video::{LtxLoader, WanLoader};

/// Residency of LTX stages between requests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum LtxResidency {
    /// Choose according to the device working set.
    #[default]
    Auto,
    /// Release each stage as it finishes.
    Staged,
    /// Retain the diffusion transformer and autoencoders.
    DitAndVae,
    /// Retain all stages.
    All,
}

checkpoint! {
    /// LTX-2.5 audio and video generation.
    Ltx { residency: LtxResidency = LtxResidency::Auto }
}

impl Ltx {
    /// Selects model residency across requests.
    pub fn residency(mut self, policy: LtxResidency) -> Self {
        self.residency = policy;
        self
    }
    fn check(&self) -> Result<(), HostError> {
        self.source
            .validate(&[GEMMA_REL, DIT_DISTILLED_REL, VIDEO_VAE_CONV_REL])
    }
    fn install(
        &self,
        backend: &Backend,
        ctx: &mut PluginContext<'_>,
        mode: RegistrationMode,
    ) -> Result<PluginRegistration, HostError> {
        let policy = match self.residency {
            LtxResidency::Auto => ResidencyPolicy::Auto,
            LtxResidency::Staged => ResidencyPolicy::None,
            LtxResidency::DitAndVae => ResidencyPolicy::DitAndVae,
            LtxResidency::All => ResidencyPolicy::All,
        };
        let loader = LtxLoader::new(backend.inner.clone(), self.source.dir.clone(), policy);
        self.source
            .register(ctx, mode, "ltx", ModelCapability::Video, 22 << 30, loader)
    }
}

/// Wan 2.2 model variant.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum WanVariant {
    /// Detect from files under the supplied checkpoint only.
    #[default]
    Auto,
    /// Text and image to video, 5B.
    Ti2v5b,
    /// Image to video, A14B.
    I2vA14b,
    /// Text to video, A14B.
    T2vA14b,
}

checkpoint! {
    /// Wan 2.2 video generation.
    Wan { variant: WanVariant = WanVariant::Auto, tokenizer: Option<PathBuf> = None }
}

impl Wan {
    /// Requests a specific set of weights.
    pub fn variant(mut self, variant: WanVariant) -> Self {
        self.variant = variant;
        self
    }
    /// Supplies a local UMT5 tokenizer if the checkpoint lacks one.
    pub fn tokenizer_fallback(mut self, path: impl Into<PathBuf>) -> Self {
        self.tokenizer = Some(path.into());
        self
    }

    /// Resolve a daemon override once, before falling back to cached variants.
    #[doc(hidden)]
    pub fn resolve_for_serve(self) -> Result<Self, HostError> {
        let variant = match self.resolve()? {
            Variant::I2vA14b => WanVariant::I2vA14b,
            Variant::Ti2v5b => WanVariant::Ti2v5b,
            Variant::T2vA14b => WanVariant::T2vA14b,
        };
        Ok(self.variant(variant))
    }

    fn resolve(&self) -> Result<Variant, HostError> {
        let variant = match self.variant {
            WanVariant::Auto => None,
            WanVariant::Ti2v5b => Some(Variant::Ti2v5b),
            WanVariant::I2vA14b => Some(Variant::I2vA14b),
            WanVariant::T2vA14b => Some(Variant::T2vA14b),
        };
        WanModelRegistry::new(self.source.dir.clone())
            .discover_variant(variant, self.tokenizer.as_deref())
            .map(|paths| paths.variant)
            .map_err(|err| self.source.invalid(err))
    }

    fn check(&self) -> Result<(), HostError> {
        self.source.validate(&[])?;
        self.resolve().map(|_| ())
    }

    fn install(
        &self,
        backend: &Backend,
        ctx: &mut PluginContext<'_>,
        mode: RegistrationMode,
    ) -> Result<PluginRegistration, HostError> {
        let variant = match (mode, self.variant) {
            (RegistrationMode::Serve, WanVariant::I2vA14b) => Variant::I2vA14b,
            (RegistrationMode::Serve, WanVariant::Ti2v5b) => Variant::Ti2v5b,
            (RegistrationMode::Serve, WanVariant::T2vA14b) => Variant::T2vA14b,
            _ => self.resolve()?,
        };
        let gib = match variant {
            Variant::Ti2v5b => 12,
            Variant::I2vA14b | Variant::T2vA14b => 22,
        };
        let loader = WanLoader::new(
            backend.inner.clone(),
            self.source.dir.clone(),
            Some(variant),
            self.tokenizer.clone(),
        );
        self.source
            .register(ctx, mode, "wan", ModelCapability::Video, gib << 30, loader)
    }
}
