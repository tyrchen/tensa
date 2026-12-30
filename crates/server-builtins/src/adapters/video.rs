//! Explicit LTX, Wan, and MovieRoll checkpoint registration.

use std::path::PathBuf;

use tensa_ltx::pipeline::{
    ResidencyPolicy,
    models::{DIT_DISTILLED_REL, GEMMA_REL, VIDEO_VAE_CONV_REL},
};
use tensa_movieroll::{MovieRollModelRegistry, QuantFormat as MovieRollQuant};
use tensa_runtime::ModelCapability;
use tensa_wan::{core::WanVariant as Variant, pipeline::WanModelRegistry};

use super::*;
use crate::{
    video::{LtxLoader, WanLoader},
    video_movieroll::MovieRollLoader,
};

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
    Ltx { residency: LtxResidency = LtxResidency::Auto } family "ltx"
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
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let policy = match self.residency {
            LtxResidency::Auto => ResidencyPolicy::Auto,
            LtxResidency::Staged => ResidencyPolicy::None,
            LtxResidency::DitAndVae => ResidencyPolicy::DitAndVae,
            LtxResidency::All => ResidencyPolicy::All,
        };
        let loader = LtxLoader::new(ctx.backend.device(), self.source.dir.clone(), policy);
        let mut reg = self
            .source
            .register(ctx, "ltx", ModelCapability::Video, 22 << 30, loader)?;
        reg.v1_router = managed::mount_once(ctx, "video", crate::video::build_video_v1_router);
        Ok(reg)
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
    Wan { variant: WanVariant = WanVariant::Auto, tokenizer: Option<PathBuf> = None } family "wan"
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
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let variant = self.resolve()?;
        let gib = match variant {
            Variant::Ti2v5b => 12,
            Variant::I2vA14b | Variant::T2vA14b => 28,
        };
        let loader = WanLoader::new(
            ctx.backend.device(),
            self.source.dir.clone(),
            Some(variant),
            self.tokenizer.clone(),
        );
        let mut reg =
            self.source
                .register(ctx, "wan", ModelCapability::Video, gib << 30, loader)?;
        reg.v1_router = managed::mount_once(ctx, "video", crate::video::build_video_v1_router);
        Ok(reg)
    }
}

checkpoint! {
    /// MovieRoll streaming long-form T2V / I2V / multi-event video generation (`clade:RFC-170`).
    MovieRoll { shared_root: Option<PathBuf> = None } family "movieroll"
}

impl MovieRoll {
    /// Supplies an explicit root directory holding shared `vae/` and `text_encoder/` artifacts.
    pub fn shared_root(mut self, path: impl Into<PathBuf>) -> Self {
        self.shared_root = Some(path.into());
        self
    }

    fn discover_paths(&self) -> Result<tensa_movieroll::MovieRollModelPaths, HostError> {
        let mut reg = MovieRollModelRegistry::new(self.source.dir.clone());
        if let Some(ref shared) = self.shared_root {
            reg = reg.with_shared_root(shared.clone());
        }
        reg.discover().map_err(|err| self.source.invalid(err))
    }

    fn check(&self) -> Result<(), HostError> {
        self.source.validate(&[])?;
        self.discover_paths().map(|_| ())
    }

    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let paths = self.discover_paths()?;
        let estimated_gib: u64 = match paths.metadata.quant_format {
            MovieRollQuant::Int8RowwiseW8A8 => 8,
            MovieRollQuant::Bf16 | MovieRollQuant::Fp32 => 20,
        };
        let loader = MovieRollLoader::new(
            ctx.backend.device(),
            self.source.dir.clone(),
            self.shared_root.clone(),
        );
        let mut reg = self.source.register(
            ctx,
            "movieroll",
            ModelCapability::Video,
            estimated_gib << 30,
            loader,
        )?;
        reg.v1_router = managed::mount_once(ctx, "video", crate::video::build_video_v1_router);
        Ok(reg)
    }
}
