//! On-demand FLUX.1-schnell Text-to-Image + runtime LoRA loader backed by
//! [`tensa_runtime::ModelManager`].
#![forbid(unsafe_code)]

use std::{any::Any, collections::BTreeMap, fmt, path::PathBuf, sync::Arc};

use tensa_core::Backend;
use tensa_flux_schnell::{FluxPipeline, ImageGenConfig};
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, Result as RuntimeResult,
    RuntimeError,
};

use super::z_image::{LoadedZImage, is_z_image_descriptor};

/// Encoded PNG output produced by a [`FluxEngine`].
#[derive(Debug, Clone)]
pub struct FluxGenerated {
    /// Encoded PNG bytes.
    pub png_bytes: Vec<u8>,
    /// Number of runtime LoRA adapters applied during generation.
    pub active_loras: usize,
}

/// Object-safe synchronous backend interface for FLUX.1-schnell image generation.
pub trait FluxEngine: fmt::Debug + Send + Sync + 'static {
    /// Generates one PNG image for `prompt` using `cfg`.
    ///
    /// # Errors
    /// Returns a human-readable error if generation or PNG encoding fails.
    fn generate_png(&self, prompt: &str, cfg: &ImageGenConfig) -> Result<FluxGenerated, String>;

    /// Runtime metadata advertised under `/v1/runtime/models`.
    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        BTreeMap::from([("engine".to_owned(), "flux-schnell".to_owned())])
    }
}

#[derive(Debug)]
enum FluxHandle {
    Native(Arc<FluxPipeline<tensa::DefaultBackend>>),
    Custom(Arc<dyn FluxEngine>),
}

/// Resident FLUX.1-schnell image generation pipeline registered inside
/// [`tensa_runtime::ModelManager`].
#[derive(Debug)]
pub struct LoadedFlux {
    handle: Option<FluxHandle>,
    backend: Option<Arc<tensa::DefaultBackend>>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: BTreeMap<String, String>,
}

impl LoadedFlux {
    /// Initializes a [`FluxPipeline`] sharing the daemon's [`tensa::DefaultBackend`].
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if checkpoint validation fails.
    pub fn load_on(
        backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_dir: PathBuf,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        let pipeline = FluxPipeline::load(Arc::clone(&backend), &model_dir).map_err(|err| {
            RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: err.to_string(),
            }
        })?;
        Ok(Self {
            handle: Some(FluxHandle::Native(Arc::new(pipeline))),
            backend: Some(backend),
            model_id,
            memory_bytes: estimated_floor_bytes,
            capabilities: vec![ModelCapability::Image],
            runtime_metadata: BTreeMap::from([("engine".to_owned(), "flux-schnell".to_owned())]),
        })
    }

    /// Wraps a custom [`FluxEngine`] (such as an offline mock engine for tests) as a
    /// [`LoadedModel`].
    #[must_use]
    pub fn from_engine(
        model_id: impl Into<String>,
        memory_bytes: u64,
        engine: Arc<dyn FluxEngine>,
    ) -> Self {
        let runtime_metadata = engine.runtime_metadata();
        Self {
            handle: Some(FluxHandle::Custom(engine)),
            backend: None,
            model_id: model_id.into(),
            memory_bytes,
            capabilities: vec![ModelCapability::Image],
            runtime_metadata,
        }
    }

    /// Clones the thread-safe native [`FluxPipeline`] handle if loaded natively.
    #[must_use]
    pub fn pipeline(&self) -> Option<Arc<FluxPipeline<tensa::DefaultBackend>>> {
        match self.handle.as_ref() {
            Some(FluxHandle::Native(pipe)) => Some(Arc::clone(pipe)),
            _ => None,
        }
    }

    /// Clones an executable [`FluxRunner`] supporting both native and custom FLUX engines.
    #[must_use]
    pub(crate) fn runner(&self) -> Option<FluxRunner> {
        match self.handle.as_ref()? {
            FluxHandle::Native(pipe) => Some(FluxRunner::Native(Arc::clone(pipe))),
            FluxHandle::Custom(engine) => Some(FluxRunner::Custom(Arc::clone(engine))),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum FluxRunner {
    Native(Arc<FluxPipeline<tensa::DefaultBackend>>),
    Custom(Arc<dyn FluxEngine>),
}

impl FluxRunner {
    pub(crate) fn generate_png(
        &self,
        prompt: &str,
        cfg: &ImageGenConfig,
    ) -> Result<FluxGenerated, String> {
        match self {
            Self::Native(pipeline) => {
                let img = pipeline
                    .generate(prompt, cfg)
                    .map_err(|err| err.to_string())?;
                let png_bytes = img.to_png_bytes().map_err(|err| err.to_string())?;
                Ok(FluxGenerated {
                    png_bytes,
                    active_loras: img.active_loras,
                })
            }
            Self::Custom(engine) => engine.generate_png(prompt, cfg),
        }
    }
}

impl Drop for LoadedFlux {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            if let Some(ref backend) = self.backend {
                backend.with_autoreleasepool(|| {
                    drop(handle);
                });
                tracing::info!(
                    model_id = %self.model_id,
                    allocated_mib = backend.current_allocated_bytes() / (1024 * 1024),
                    "FLUX.1-schnell pipeline evicted and reclaimed GPU memory"
                );
            } else {
                drop(handle);
            }
        }
    }
}

impl LoadedModel for LoadedFlux {
    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        self.runtime_metadata.clone()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] for image checkpoints sharing a single [`tensa::DefaultBackend`].
///
/// Loads `FLUX.1-schnell` checkpoints natively and automatically delegates to [`LoadedZImage`]
/// when pointed at a `Tongyi-MAI/Z-Image-Turbo` checkpoint directory or descriptor.
#[derive(Debug)]
pub struct FluxLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
}

impl FluxLoader {
    /// Creates a new on-demand FLUX.1-schnell / Z-Image loader sharing `backend`.
    #[must_use]
    pub const fn new(backend: Arc<tensa::DefaultBackend>, model_dir: PathBuf) -> Self {
        Self { backend, model_dir }
    }
}

impl ModelLoader for FluxLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        if is_z_image_descriptor(desc, &dir) {
            let loaded = LoadedZImage::load_on(
                Arc::clone(&self.backend),
                desc.id.clone(),
                dir,
                desc.estimated_bytes,
            )?;
            return Ok(Box::new(loaded));
        }
        let loaded = LoadedFlux::load_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            dir,
            desc.estimated_bytes,
        )?;
        Ok(Box::new(loaded))
    }
}
