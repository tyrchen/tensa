//! Shared `tensa-runtime` mock memory drivers, stub loaded models, configurable loaders,
//! and platform state builders for `tensa-server-builtins` integration tests.
#![allow(dead_code, clippy::expect_used, clippy::unwrap_used)]

use std::{
    any::Any,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use tensa_core::{DeviceKind, MetalTier};
use tensa_runtime::{
    ArtifactStore, JobManager, LoadedModel, MemoryDriver, ModelCapability, ModelDescriptor,
    ModelLoader, ModelManager, Result as RuntimeResult, RuntimeConfig, RuntimeError,
};
use tensa_server::TensaServerState;

#[derive(Debug)]
pub struct MockMemoryDriver {
    pub device_name: String,
    pub working_set_bytes: u64,
    pub allocated: Arc<AtomicU64>,
    pub reclaim_calls: Arc<AtomicUsize>,
}

impl Default for MockMemoryDriver {
    fn default() -> Self {
        Self::named("Tensa-Test-MockGPU", 16 * 1024 * 1024 * 1024)
    }
}

impl MockMemoryDriver {
    pub fn new(working_set_bytes: u64) -> Self {
        Self::named("Tensa-Test-MockGPU", working_set_bytes)
    }

    pub fn named(name: impl Into<String>, working_set_bytes: u64) -> Self {
        Self {
            device_name: name.into(),
            working_set_bytes,
            allocated: Arc::new(AtomicU64::new(0)),
            reclaim_calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl MemoryDriver for MockMemoryDriver {
    fn device_name(&self) -> String {
        self.device_name.clone()
    }
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::Metal
    }
    fn metal_tier(&self) -> Option<MetalTier> {
        Some(MetalTier::Metal4)
    }
    fn recommended_max_working_set_bytes(&self) -> u64 {
        self.working_set_bytes
    }
    fn current_allocated_bytes(&self) -> u64 {
        self.allocated.load(Ordering::Relaxed)
    }
    fn reclaim(&self, drop_handle: Box<dyn FnOnce() + Send + 'static>) {
        self.reclaim_calls.fetch_add(1, Ordering::Relaxed);
        drop_handle();
    }
}

#[derive(Debug)]
pub struct StubLoadedModel {
    pub bytes: u64,
    pub caps: Vec<ModelCapability>,
    pub drops: Option<Arc<AtomicUsize>>,
}

impl Drop for StubLoadedModel {
    fn drop(&mut self) {
        if let Some(ref d) = self.drops {
            d.fetch_add(1, Ordering::SeqCst);
        }
    }
}

impl LoadedModel for StubLoadedModel {
    fn memory_bytes(&self) -> u64 {
        self.bytes
    }
    fn capabilities(&self) -> &[ModelCapability] {
        &self.caps
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Debug)]
pub struct StubModelLoader {
    fixed_caps: Option<Vec<ModelCapability>>,
    fixed_bytes: Option<u64>,
    pub fail: Arc<AtomicBool>,
    pub delay_ms: Arc<AtomicU64>,
    pub load_calls: Arc<AtomicUsize>,
    pub drop_calls: Arc<AtomicUsize>,
}

impl Default for StubModelLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl StubModelLoader {
    pub fn new() -> Self {
        Self {
            fixed_caps: None,
            fixed_bytes: None,
            fail: Arc::new(AtomicBool::new(false)),
            delay_ms: Arc::new(AtomicU64::new(0)),
            load_calls: Arc::new(AtomicUsize::new(0)),
            drop_calls: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub fn fixed(caps: Vec<ModelCapability>, bytes: u64) -> Self {
        Self {
            fixed_caps: Some(caps),
            fixed_bytes: Some(bytes),
            ..Self::new()
        }
    }
}

impl ModelLoader for StubModelLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        self.load_calls.fetch_add(1, Ordering::SeqCst);
        let delay = self.delay_ms.load(Ordering::Relaxed);
        if delay > 0 {
            std::thread::sleep(Duration::from_millis(delay));
        }
        if self.fail.load(Ordering::SeqCst) {
            return Err(RuntimeError::LoadFailed {
                id: desc.id.clone(),
                reason: "injected chaos loader failure".to_owned(),
            });
        }
        Ok(Box::new(StubLoadedModel {
            bytes: self.fixed_bytes.unwrap_or(desc.estimated_bytes),
            caps: self
                .fixed_caps
                .clone()
                .unwrap_or_else(|| desc.capabilities.clone()),
            drops: Some(Arc::clone(&self.drop_calls)),
        }))
    }
}

pub fn make_descriptor(
    id: &str,
    family: &str,
    caps: Vec<ModelCapability>,
    bytes: u64,
) -> ModelDescriptor {
    ModelDescriptor {
        id: id.to_owned(),
        family: family.to_owned(),
        capabilities: caps,
        estimated_bytes: bytes,
        source_path: Some(PathBuf::from(format!("/virtual/test/{id}"))),
        default_keep_alive_s: Some(300),
    }
}

pub fn register_stub_model(
    models: &ModelManager,
    id: &str,
    family: &str,
    cap: ModelCapability,
    bytes: u64,
) {
    models.register_model(
        ModelDescriptor {
            id: id.to_owned(),
            family: family.to_owned(),
            capabilities: vec![cap],
            estimated_bytes: bytes,
            source_path: None,
            default_keep_alive_s: Some(300),
        },
        Arc::new(StubModelLoader::fixed(vec![cap], bytes)),
    );
}

pub type PlatformBundle = (
    tempfile::TempDir,
    ModelManager,
    JobManager,
    ArtifactStore,
    TensaServerState,
);

pub fn new_platform_bundle(
    driver: Arc<dyn MemoryDriver>,
    runtime_cfg: RuntimeConfig,
    version: &'static str,
) -> PlatformBundle {
    let dir = tempfile::tempdir().expect("tempdir");
    let models = ModelManager::new(driver, runtime_cfg);
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(dir.path()).expect("open ArtifactStore");
    let state = TensaServerState::new(models.clone(), jobs.clone(), artifacts.clone(), version);
    (dir, models, jobs, artifacts, state)
}

pub fn new_default_platform(version: &'static str) -> PlatformBundle {
    new_platform_bundle(
        Arc::new(MockMemoryDriver::default()),
        RuntimeConfig::default(),
        version,
    )
}
