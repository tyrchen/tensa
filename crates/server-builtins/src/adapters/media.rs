//! Music, image, and SVG generation adapters.

use tensa_runtime::ModelCapability;

use super::*;

#[cfg(feature = "music")]
/// ACE music weight format.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MusicPrecision {
    /// Four-bit weights.
    #[default]
    Int4,
    /// Eight-bit weights.
    Int8,
    /// Dense BF16 weights.
    Bf16,
}

#[cfg(feature = "music")]
checkpoint! {
    /// ACE-Music-V1-Flash generation.
    AceMusic { precision: MusicPrecision = MusicPrecision::Int4, loop_depth: u8 = 2 } family "ace-music"
}

#[cfg(feature = "music")]
impl AceMusic {
    /// Selects the load-time weight format.
    pub fn precision(mut self, precision: MusicPrecision) -> Self {
        self.precision = precision;
        self
    }
    /// Sets the recurrent loop depth (1–3, default 2).
    pub fn loop_depth(mut self, depth: u8) -> Self {
        self.loop_depth = depth;
        self
    }
    fn depth(&self) -> Result<tensa_ace_music::core::LoopDepth, HostError> {
        self.loop_depth
            .try_into()
            .map_err(|_| HostError::InvalidConfiguration("music loop depth must be 1–3".into()))
    }
    fn check(&self) -> Result<(), HostError> {
        self.depth()?;
        // Accept both BF16 `lm/` and pre-quantized `lm-mlx-4bit/` checkpoint layouts.
        self.source
            .validate(crate::detectors::ACE_MUSIC_BASE_FILES)?;
        let has_lm = crate::detectors::has_ace_music_lm(|rel| self.source.dir.join(rel).is_file());
        if !has_lm {
            return self.source.validate(crate::ACE_MUSIC_REQUIRED_FILES);
        }
        Ok(())
    }
    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let precision = match self.precision {
            MusicPrecision::Int4 => tensa_ace_music::core::WeightPrecision::Int4,
            MusicPrecision::Int8 => tensa_ace_music::core::WeightPrecision::Int8,
            MusicPrecision::Bf16 => tensa_ace_music::core::WeightPrecision::Bf16,
        };
        let loader = crate::music::AceMusicLoader::new(
            ctx.backend.device(),
            self.source.dir.clone(),
            precision,
            self.depth()?,
        );
        let mut reg =
            self.source
                .register(ctx, "ace-music", ModelCapability::Music, 7200 << 20, loader)?;
        reg.v1_router = managed::mount_once(ctx, "music", crate::music::build_music_v1_router);
        Ok(reg)
    }
}

#[cfg(feature = "music")]
/// GroovaMusic weight precision profile (`clade:RFC-174`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GroovaPrecision {
    /// Pareto-optimal hybrid: Q4 for LM/Encoder + Q8 for FlowHead DiT (~3.5 GiB).
    #[default]
    HybridQ4Q8,
    /// Lossless-DiT hybrid: Q4 for LM/Encoder + BF16 for FlowHead DiT (~4.1 GiB).
    HybridQ4Bf16,
    /// Full 8-bit MLX affine group-64 weights (~4.2 GiB).
    Q8,
    /// Full 4-bit MLX affine group-64 weights (~2.7 GiB).
    Q4,
    /// Lossless BF16 weights (~7.2 GiB).
    Bf16,
}

#[cfg(feature = "music")]
checkpoint! {
    /// GroovaMusic Producer + 48 kHz stereo MSVAE generation (`clade:RFC-174`).
    GroovaMusic { precision: GroovaPrecision = GroovaPrecision::HybridQ4Q8 } family "groova-music"
}

#[cfg(feature = "music")]
impl GroovaMusic {
    /// Selects the load-time weight precision profile.
    pub fn precision(mut self, precision: GroovaPrecision) -> Self {
        self.precision = precision;
        self
    }

    fn check(&self) -> Result<(), HostError> {
        self.source
            .validate(crate::detectors::GROOVA_MUSIC_REQUIRED_FILES)
    }

    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let precision = match self.precision {
            GroovaPrecision::HybridQ4Q8 => tensa_groova::Precision::HybridQ4Q8,
            GroovaPrecision::HybridQ4Bf16 => tensa_groova::Precision::HybridQ4Bf16,
            GroovaPrecision::Q8 => tensa_groova::Precision::Q8,
            GroovaPrecision::Q4 => tensa_groova::Precision::Q4,
            GroovaPrecision::Bf16 => tensa_groova::Precision::Bf16,
        };
        let loader = crate::music_groova::GroovaMusicLoader::new(
            ctx.backend.device(),
            self.source.dir.clone(),
            precision,
        );
        let mut reg = self.source.register(
            ctx,
            "groova-music",
            ModelCapability::Music,
            precision.estimated_resident_bytes(),
            loader,
        )?;
        reg.v1_router = managed::mount_once(ctx, "music", crate::music::build_music_v1_router);
        Ok(reg)
    }
}

#[cfg(feature = "image")]
checkpoint! {
    /// FLUX.1-schnell generation. Generation and LoRA options are per request.
    FluxSchnell {} family "flux-schnell"
}
#[cfg(feature = "image")]
impl FluxSchnell {
    fn check(&self) -> Result<(), HostError> {
        self.source
            .validate(&["flux1-schnell.safetensors", "ae.safetensors"])
    }
    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let loader = crate::image::FluxLoader::new(ctx.backend.device(), self.source.dir.clone());
        let mut reg = self.source.register(
            ctx,
            "flux-schnell",
            ModelCapability::Image,
            24 << 30,
            loader,
        )?;
        reg.v1_router = managed::mount_once(ctx, "image", crate::image::build_image_v1_router);
        Ok(reg)
    }
}

#[cfg(feature = "image")]
checkpoint! {
    /// `Tongyi-MAI/Z-Image-Turbo` (6B S3-DiT) image generation (`clade:RFC-176`, `clade:DES-604`).
    ZImage {} family "z-image"
}
#[cfg(feature = "image")]
impl ZImage {
    fn check(&self) -> Result<(), HostError> {
        self.source.validate(&[])?;
        if !crate::image::is_z_image_dir(&self.source.dir) {
            return Err(self
                .source
                .invalid("missing Z-Image model_index.json or S3-DiT config.json"));
        }
        Ok(())
    }
    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let loader = crate::image::ZImageLoader::new(ctx.backend.device(), self.source.dir.clone());
        let mut reg =
            self.source
                .register(ctx, "z-image", ModelCapability::Image, 12 << 30, loader)?;
        reg.v1_router = managed::mount_once(ctx, "image", crate::image::build_image_v1_router);
        Ok(reg)
    }
}

#[cfg(feature = "svg")]
/// Unlimited-SVG projection precision.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SvgPrecision {
    /// Eight-bit weights.
    #[default]
    Q8,
    /// Four-bit weights.
    Q4,
    /// Dense BF16 weights.
    Bf16,
}

#[cfg(feature = "svg")]
checkpoint! {
    /// Unlimited-SVG raster vectorization.
    UnlimitedSvg { precision: SvgPrecision = SvgPrecision::Q8 } family "unlimited-svg"
}

#[cfg(feature = "svg")]
impl UnlimitedSvg {
    /// Selects the weight format.
    pub fn precision(mut self, precision: SvgPrecision) -> Self {
        self.precision = precision;
        self
    }
    fn check(&self) -> Result<(), HostError> {
        self.source.validate(&[
            "config.json",
            "tokenizer.json",
            "model-00001-of-000001.safetensors",
        ])
    }
    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let (precision, mib) = match self.precision {
            SvgPrecision::Bf16 => (tensa_unlimited_svg::core::Precision::Bf16, 7200_u64),
            SvgPrecision::Q8 => (tensa_unlimited_svg::core::Precision::Q8, 4000),
            SvgPrecision::Q4 => (tensa_unlimited_svg::core::Precision::Q4, 2500),
        };
        let loader = crate::svg::UnlimitedSvgLoader::new(
            ctx.backend.device(),
            self.source.dir.clone(),
            precision,
            18_432,
        );
        let mut reg = self.source.register(
            ctx,
            "unlimited-svg",
            ModelCapability::Svg,
            mib << 20,
            loader,
        )?;
        reg.v1_router = managed::mount_once(ctx, "svg", crate::svg::build_svg_v1_router);
        Ok(reg)
    }
}

#[cfg(all(test, feature = "music"))]
mod tests {
    use super::*;

    #[test]
    fn test_should_validate_music_depth_without_discovery() -> Result<(), HostError> {
        let model = AceMusic::new("music", "");
        assert_eq!(model.depth()?, tensa_ace_music::core::LoopDepth::Two);
        assert_eq!(model.precision, MusicPrecision::Int4);
        for depth in [0, 4] {
            assert!(matches!(
                model.clone().loop_depth(depth).check(),
                Err(HostError::InvalidConfiguration(_))
            ));
        }
        assert!(matches!(
            model.check(),
            Err(HostError::InvalidCheckpoint { .. })
        ));
        Ok(())
    }
}
