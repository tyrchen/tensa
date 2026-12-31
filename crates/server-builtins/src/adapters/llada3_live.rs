//! `LLaDA3.0-Live` full-duplex speech-to-speech server adapter (`clade:RFC-175`, `clade:DES-598`).
#![forbid(unsafe_code)]

use tensa_llada3_live::{DecodeMode, WeightPrecision};
use tensa_runtime::ModelCapability;

use super::*;
use crate::llada3_live::{Llada3LiveLoader, Llada3LiveRouterState, llada3_live_v1_router};

checkpoint! {
    /// End-to-end `inclusionAI/LLaDA3.0-Live` full-duplex speech-to-speech model.
    Llada3Live {
        precision: WeightPrecision = WeightPrecision::MixedQ4Q8,
        decode_mode: DecodeMode = DecodeMode::Ar,
    } family "llada3-live"
}

impl Llada3Live {
    /// Selects weight storage precision (`Bf16`, `MixedQ4Q8`, or `FullQ4`).
    pub const fn precision(mut self, precision: WeightPrecision) -> Self {
        self.precision = precision;
        self
    }

    /// Selects Thinker decoding mode (`Ar` or `SelfSpec`).
    pub const fn decode_mode(mut self, mode: DecodeMode) -> Self {
        self.decode_mode = mode;
        self
    }

    fn check(&self) -> Result<(), HostError> {
        let thinker_cfg = self.source.dir.join("thinker/config.json");
        let talker_cfg = self.source.dir.join("talker/config.json");
        if !thinker_cfg.is_file() || !talker_cfg.is_file() {
            return Err(HostError::InvalidConfiguration(
                "llada3-live checkpoint requires thinker/config.json and talker/config.json".into(),
            ));
        }
        Ok(())
    }

    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let est_bytes = match self.precision {
            WeightPrecision::Bf16 => 22u64 << 30,
            WeightPrecision::FullQ4 => 8u64 << 30,
            WeightPrecision::MixedQ4Q8 | _ => 10u64 << 30,
        };
        let loader = Llada3LiveLoader::new(
            ctx.backend.device(),
            self.source.dir.clone(),
            self.precision,
            self.decode_mode,
        );
        let mut reg = self.source.register(
            ctx,
            "llada3-live",
            ModelCapability::Realtime,
            est_bytes,
            loader,
        )?;
        reg.advertised_capabilities.push("realtime".into());
        reg.advertised_capabilities.push("llada3-live".into());
        reg.v1_router = Some(llada3_live_v1_router(Llada3LiveRouterState {
            models: ctx.models.clone(),
            model_id: self.source.id.clone(),
        }));
        Ok(reg)
    }
}
