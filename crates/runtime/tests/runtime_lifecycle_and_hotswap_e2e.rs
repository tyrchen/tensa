//! Strictly orthogonal E2E tests for `tensa-runtime`: 50-cycle zero-leak lifecycle,
//! multi-model fault isolation, atomic alias/slot hot-swap, graceful shutdown & cancellation
//! safety, adversarial config/path/resource limits, and 16-thread contention (`clade:VP-50` D48).
//!
//! 100% cross-platform: zero Metal/CUDA hardware assumptions so this suite runs identically on
//! macOS and GPU-less Linux/CUDA CI runners.
#![forbid(unsafe_code)]

use std::{
    any::Any,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use anyhow::Result;
use rusqlite::Connection;
use serde_json::json;
use tensa_core::{DeviceKind, MetalTier};
use tensa_runtime::{
    AcquireOptions, ArtifactStore, JobManager, JobState, LoadedModel, MemoryDriver,
    ModelCapability, ModelDescriptor, ModelLoader, ModelManager, ModelState, RuntimeConfig,
    RuntimeError, RuntimeEvent,
};
use tokio::sync::{Barrier, Notify, broadcast};

// ===========================================================================
// Shared synthetic test harness (100% cross-platform, zero GPU assumptions)
// ===========================================================================

#[derive(Debug)]
struct CountingDriver {
    device_name: String,
    kind: DeviceKind,
    tier: Option<MetalTier>,
    recommended_max_bytes: u64,
    allocated: Arc<AtomicU64>,
    peak_allocated: Arc<AtomicU64>,
    reclaim_calls: Arc<AtomicUsize>,
}

impl CountingDriver {
    fn new(recommended_max_bytes: u64) -> Self {
        Self::with_kind(
            "Synthetic Cross-Platform Device",
            DeviceKind::Cpu,
            None,
            recommended_max_bytes,
        )
    }

    fn with_kind(
        name: &str,
        kind: DeviceKind,
        tier: Option<MetalTier>,
        recommended_max_bytes: u64,
    ) -> Self {
        Self {
            device_name: name.to_owned(),
            kind,
            tier,
            recommended_max_bytes,
            allocated: Arc::new(AtomicU64::new(0)),
            peak_allocated: Arc::new(AtomicU64::new(0)),
            reclaim_calls: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn record_alloc(&self, bytes: u64) {
        let now = self.allocated.fetch_add(bytes, Ordering::SeqCst) + bytes;
        let mut prev = self.peak_allocated.load(Ordering::SeqCst);
        while now > prev {
            match self.peak_allocated.compare_exchange(
                prev,
                now,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => break,
                Err(actual) => prev = actual,
            }
        }
    }

    fn reclaim_count(&self) -> usize {
        self.reclaim_calls.load(Ordering::SeqCst)
    }

    fn peak_bytes(&self) -> u64 {
        self.peak_allocated.load(Ordering::SeqCst)
    }
}

impl MemoryDriver for CountingDriver {
    fn device_name(&self) -> String {
        self.device_name.clone()
    }

    fn device_kind(&self) -> DeviceKind {
        self.kind
    }

    fn metal_tier(&self) -> Option<MetalTier> {
        self.tier
    }

    fn current_allocated_bytes(&self) -> u64 {
        self.allocated.load(Ordering::SeqCst)
    }

    fn recommended_max_working_set_bytes(&self) -> u64 {
        self.recommended_max_bytes
    }

    fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
        self.reclaim_calls.fetch_add(1, Ordering::SeqCst);
        f();
    }
}

#[derive(Debug)]
struct VersionedModel {
    version: u32,
    bytes: u64,
    caps: Vec<ModelCapability>,
    allocated: Arc<AtomicU64>,
    live_instances: Arc<AtomicUsize>,
    infer_calls: AtomicUsize,
}

impl VersionedModel {
    fn infer(&self, token: u64) -> u64 {
        self.infer_calls.fetch_add(1, Ordering::SeqCst);
        token.wrapping_mul(31).wrapping_add(u64::from(self.version))
    }
}

impl Drop for VersionedModel {
    fn drop(&mut self) {
        self.allocated.fetch_sub(self.bytes, Ordering::SeqCst);
        self.live_instances.fetch_sub(1, Ordering::SeqCst);
    }
}

impl LoadedModel for VersionedModel {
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
struct AltEngineModel {
    tag: &'static str,
    bytes: u64,
    caps: Vec<ModelCapability>,
    allocated: Arc<AtomicU64>,
}

impl Drop for AltEngineModel {
    fn drop(&mut self) {
        self.allocated.fetch_sub(self.bytes, Ordering::SeqCst);
    }
}

impl LoadedModel for AltEngineModel {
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

#[derive(Debug, Clone)]
enum LoaderMode {
    Ok,
    Fail(String),
    Panic(String),
}

#[derive(Debug)]
struct ConfigurableLoader {
    version: u32,
    driver: Arc<CountingDriver>,
    live_instances: Arc<AtomicUsize>,
    load_calls: Arc<AtomicUsize>,
    delay: Duration,
    actual_bytes_override: Option<u64>,
    mode: Mutex<LoaderMode>,
    on_enter_load: Option<Arc<Notify>>,
    release_gate: Option<Arc<AtomicBool>>,
}

impl ConfigurableLoader {
    fn new(version: u32, driver: Arc<CountingDriver>) -> Self {
        Self {
            version,
            driver,
            live_instances: Arc::new(AtomicUsize::new(0)),
            load_calls: Arc::new(AtomicUsize::new(0)),
            delay: Duration::ZERO,
            actual_bytes_override: None,
            mode: Mutex::new(LoaderMode::Ok),
            on_enter_load: None,
            release_gate: None,
        }
    }

    fn with_delay(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }

    fn with_actual_bytes(mut self, bytes: u64) -> Self {
        self.actual_bytes_override = Some(bytes);
        self
    }

    fn with_mode(self, mode: LoaderMode) -> Self {
        if let Ok(mut g) = self.mode.lock() {
            *g = mode;
        }
        self
    }

    fn with_gate(mut self, on_enter: Arc<Notify>, gate: Arc<AtomicBool>) -> Self {
        self.on_enter_load = Some(on_enter);
        self.release_gate = Some(gate);
        self
    }

    fn set_mode(&self, mode: LoaderMode) {
        if let Ok(mut g) = self.mode.lock() {
            *g = mode;
        }
    }

    fn load_calls(&self) -> usize {
        self.load_calls.load(Ordering::SeqCst)
    }

    fn live_instances(&self) -> usize {
        self.live_instances.load(Ordering::SeqCst)
    }
}

impl ModelLoader for ConfigurableLoader {
    fn load(&self, desc: &ModelDescriptor) -> tensa_runtime::Result<Box<dyn LoadedModel>> {
        self.load_calls.fetch_add(1, Ordering::SeqCst);
        if let Some(ref notify) = self.on_enter_load {
            notify.notify_one();
        }
        if let Some(ref gate) = self.release_gate {
            while !gate.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        let mode = self.mode.lock().map_or(LoaderMode::Ok, |g| (*g).clone());
        match mode {
            LoaderMode::Ok => {
                let bytes = self.actual_bytes_override.unwrap_or(desc.estimated_bytes);
                self.driver.record_alloc(bytes);
                self.live_instances.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(VersionedModel {
                    version: self.version,
                    bytes,
                    caps: desc.capabilities.clone(),
                    allocated: Arc::clone(&self.driver.allocated),
                    live_instances: Arc::clone(&self.live_instances),
                    infer_calls: AtomicUsize::new(0),
                }))
            }
            LoaderMode::Fail(reason) => Err(RuntimeError::LoadFailed {
                id: desc.id.clone(),
                reason,
            }),
            LoaderMode::Panic(msg) => panic!("{msg}"),
        }
    }
}

#[derive(Debug)]
struct AltEngineLoader {
    tag: &'static str,
    driver: Arc<CountingDriver>,
}

impl ModelLoader for AltEngineLoader {
    fn load(&self, desc: &ModelDescriptor) -> tensa_runtime::Result<Box<dyn LoadedModel>> {
        self.driver.record_alloc(desc.estimated_bytes);
        Ok(Box::new(AltEngineModel {
            tag: self.tag,
            bytes: desc.estimated_bytes,
            caps: desc.capabilities.clone(),
            allocated: Arc::clone(&self.driver.allocated),
        }))
    }
}

fn make_desc(id: &str, bytes: u64, caps: Vec<ModelCapability>) -> ModelDescriptor {
    ModelDescriptor {
        id: id.to_owned(),
        family: "synthetic".to_owned(),
        capabilities: caps,
        estimated_bytes: bytes,
        source_path: None,
        default_keep_alive_s: None,
    }
}

async fn wait_until_unloaded(mgr: &ModelManager, id: &str) -> bool {
    for _ in 0..200 {
        let is_unloaded = mgr
            .list_models()
            .into_iter()
            .find(|m| m.descriptor.id == id)
            .is_some_and(|m| m.state == ModelState::Unloaded && m.allocated_bytes == 0);
        if is_unloaded {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    false
}

// ===========================================================================
// A. 50-Cycle Load / Infer / Unload / Reload Zero-Leak Lifecycle (8 tests)
// ===========================================================================

#[tokio::test]
async fn hs01_fifty_cycle_load_infer_unload_reload_zero_leak_and_load_count() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(100_000));
    let loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(50_000),
            ..RuntimeConfig::default()
        },
    );
    mgr.register_model(
        make_desc("cycle-chat", 4_096, vec![ModelCapability::Chat]),
        loader.clone(),
    );

    let mut rx = mgr.subscribe_events();
    for cycle in 1..=50_u32 {
        let lease = mgr.acquire("cycle-chat", AcquireOptions::default()).await?;
        let engine = lease
            .downcast_ref::<VersionedModel>()
            .ok_or_else(|| anyhow::anyhow!("downcast failed at cycle {cycle}"))?;
        assert_eq!(engine.infer(u64::from(cycle)), u64::from(cycle) * 31 + 1);
        assert_eq!(driver.current_allocated_bytes(), 4_096);
        assert_eq!(loader.live_instances(), 1);
        drop(lease);

        let unloaded = mgr.unload("cycle-chat").await?;
        assert!(unloaded, "cycle {cycle} should unload");
        assert_eq!(driver.current_allocated_bytes(), 0);
        assert_eq!(loader.live_instances(), 0);
        assert_eq!(driver.reclaim_count(), cycle as usize);

        let snap = mgr
            .list_models()
            .into_iter()
            .find(|m| m.descriptor.id == "cycle-chat")
            .ok_or_else(|| anyhow::anyhow!("missing snapshot"))?;
        assert_eq!(snap.state, ModelState::Unloaded);
        assert_eq!(snap.load_count, cycle);
        assert_eq!(snap.active_leases, 0);
        assert_eq!(snap.allocated_bytes, 0);
    }

    // First cycle must have first_load == true; subsequent 49 cycles must have first_load == false.
    let mut first_load_true_events = 0_usize;
    let mut loaded_events = 0_usize;
    while let Ok(ev) = rx.try_recv() {
        if let RuntimeEvent::ModelLoaded { first_load, .. } = ev {
            loaded_events += 1;
            if first_load {
                first_load_true_events += 1;
            }
        }
    }
    assert_eq!(loaded_events, 50);
    assert_eq!(first_load_true_events, 1);
    assert_eq!(loader.load_calls(), 50);
    assert_eq!(mgr.status().tracked_model_bytes, 0);
    Ok(())
}

#[tokio::test]
async fn hs02_fifty_cycle_multi_model_alternating_lru_thrash_bounded_memory() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(10_000));
    let loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(1_000),
            ..RuntimeConfig::default()
        },
    );
    let ids = ["thrash-a", "thrash-b", "thrash-c"];
    for id in ids {
        mgr.register_model(
            make_desc(id, 600, vec![ModelCapability::Decide]),
            loader.clone(),
        );
    }

    for cycle in 0..50_usize {
        let id = ids[cycle % ids.len()];
        let lease = mgr.acquire(id, AcquireOptions::default()).await?;
        assert!(
            driver.current_allocated_bytes() <= 1_000,
            "budget breached at cycle {cycle}: {}",
            driver.current_allocated_bytes()
        );
        assert!(mgr.status().tracked_model_bytes <= 1_000);
        drop(lease);
    }

    assert!(driver.peak_bytes() <= 1_000);
    let freed = mgr.unload_all_idle().await;
    assert!(freed >= 1);
    assert_eq!(driver.current_allocated_bytes(), 0);
    assert_eq!(loader.live_instances(), 0);
    assert_eq!(mgr.status().loaded_models, 0);
    Ok(())
}

#[tokio::test]
async fn hs03_fifty_cycle_keep_alive_zero_auto_reclaim_strict_zero_leak() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(100_000));
    let loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(50_000),
            ..RuntimeConfig::default()
        },
    );
    let mut desc = make_desc("ephemeral", 2_048, vec![ModelCapability::Embed]);
    desc.default_keep_alive_s = Some(0);
    mgr.register_model(desc, loader.clone());

    for cycle in 1..=50_usize {
        let lease = mgr.acquire("ephemeral", AcquireOptions::default()).await?;
        assert_eq!(driver.current_allocated_bytes(), 2_048);
        drop(lease);
        assert!(
            wait_until_unloaded(&mgr, "ephemeral").await,
            "cycle {cycle} did not auto-unload on keep_alive=0"
        );
        assert_eq!(driver.current_allocated_bytes(), 0);
        assert_eq!(loader.live_instances(), 0);
    }
    assert_eq!(driver.reclaim_count(), 50);
    assert_eq!(loader.load_calls(), 50);
    Ok(())
}

#[tokio::test]
async fn hs04_fifty_cycle_composite_acquire_and_unload_all_idle_zero_leak() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(100_000));
    let loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(10_000),
            ..RuntimeConfig::default()
        },
    );
    mgr.register_model(
        make_desc("atd", 1_000, vec![ModelCapability::TurnDetection]),
        loader.clone(),
    );
    mgr.register_model(
        make_desc("thinker", 4_000, vec![ModelCapability::Chat]),
        loader.clone(),
    );
    mgr.register_model(
        make_desc("tts", 2_000, vec![ModelCapability::Tts]),
        loader.clone(),
    );

    for cycle in 1..=50_usize {
        let leases = mgr
            .acquire_composite(&["atd", "thinker", "tts"], AcquireOptions::default())
            .await?;
        assert_eq!(leases.len(), 3);
        assert_eq!(driver.current_allocated_bytes(), 7_000);
        assert_eq!(loader.live_instances(), 3);
        for lease in &leases {
            assert!(lease.downcast_ref::<VersionedModel>().is_some());
        }
        drop(leases);

        let unloaded = mgr.unload_all_idle().await;
        assert_eq!(unloaded, 3, "cycle {cycle} must unload all 3 models");
        assert_eq!(driver.current_allocated_bytes(), 0);
        assert_eq!(loader.live_instances(), 0);
    }
    assert_eq!(driver.reclaim_count(), 150);
    Ok(())
}

#[tokio::test]
async fn hs05_fifty_cycle_preload_then_try_acquire_then_unload_lifecycle() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(20_000),
            ..RuntimeConfig::default()
        },
    );
    mgr.register_model(
        make_desc("warm-embed", 1_500, vec![ModelCapability::Embed]),
        loader.clone(),
    );

    for _ in 0..50 {
        assert!(mgr.try_acquire_if_ready("warm-embed").is_none());
        let snap = mgr.preload("warm-embed", AcquireOptions::default()).await?;
        assert_eq!(snap.state, ModelState::Ready);
        assert_eq!(snap.active_leases, 0);

        let lease = mgr
            .try_acquire_if_ready("warm-embed")
            .ok_or_else(|| anyhow::anyhow!("expected warm hit after preload"))?;
        assert_eq!(lease.model_id(), "warm-embed");
        drop(lease);

        assert!(mgr.unload("warm-embed").await?);
        assert!(mgr.try_acquire_if_ready("warm-embed").is_none());
        assert_eq!(driver.current_allocated_bytes(), 0);
    }
    assert_eq!(loader.live_instances(), 0);
    Ok(())
}

#[test]
fn hs06_fifty_cycle_job_create_progress_complete_monotonic_registry() -> Result<()> {
    let jm = JobManager::new();
    let mut ids = std::collections::HashSet::with_capacity(50);

    for i in 0..50_usize {
        let (rec, token) = jm.create(ModelCapability::Decide, format!("model-{i}"));
        assert!(ids.insert(rec.id.clone()), "UUID collision at {i}");
        assert!(!token.is_cancelled());

        let r1 = jm.update_progress(&rec.id, JobState::LoadingModel, 0.25, "loading")?;
        assert_eq!(r1.state, JobState::LoadingModel);
        let r2 = jm.update_progress_with_meta(
            &rec.id,
            JobState::Running,
            0.75,
            "running",
            Some(json!({"step": i})),
        )?;
        assert_eq!(r2.state, JobState::Running);
        let r3 = jm.complete_with_meta(
            &rec.id,
            Some(format!("art-{i}")),
            Some(json!({"done": true})),
        )?;
        assert_eq!(r3.state, JobState::Completed);
        assert!((r3.progress - 1.0).abs() < 1e-6);
        assert_eq!(r3.artifact_id.as_deref(), Some(format!("art-{i}").as_str()));
        let meta = r3
            .metadata
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing metadata"))?;
        assert_eq!(meta["step"], json!(i));
        assert_eq!(meta["done"], json!(true));
    }

    let all = jm.list();
    assert_eq!(all.len(), 50);
    assert!(all.iter().all(|j| j.state == JobState::Completed));
    Ok(())
}

#[tokio::test]
async fn hs07_fifty_cycle_artifact_put_get_delete_disk_and_sqlite_zero_orphan() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = ArtifactStore::open(tmp.path())?;

    for i in 0..50_usize {
        let payload = format!("artifact-payload-cycle-{i}");
        let meta = store
            .put_bytes_with_metadata(
                ModelCapability::Embed,
                "embeddinggemma-2",
                "application/octet-stream",
                "bin",
                &format!("cycle {i}"),
                payload.as_bytes(),
                Some(json!({"cycle": i})),
            )
            .await?;

        let (fetched, path) = store.get_async(&meta.id).await?;
        assert_eq!(fetched.size_bytes, payload.len() as u64);
        assert_eq!(tokio::fs::read(&path).await?, payload.as_bytes());

        store.delete(&meta.id).await?;
        assert!(matches!(
            store.get(&meta.id),
            Err(RuntimeError::ArtifactNotFound(_))
        ));
        assert!(!path.exists(), "blob leaked on disk at cycle {i}");
    }

    assert!(store.list_history(None, 100)?.is_empty());
    let mut entries = tokio::fs::read_dir(tmp.path().join("artifacts")).await?;
    assert!(entries.next_entry().await?.is_none(), "orphan blob remains");
    Ok(())
}

#[tokio::test]
async fn hs08_actual_bytes_exceeds_and_undercuts_estimated_bytes_accounting() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(100_000));
    let under_loader =
        Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)).with_actual_bytes(400));
    let over_loader =
        Arc::new(ConfigurableLoader::new(2, Arc::clone(&driver)).with_actual_bytes(2_500));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(20_000),
            ..RuntimeConfig::default()
        },
    );
    mgr.register_model(
        make_desc("smaller-than-est", 1_000, vec![ModelCapability::Chat]),
        under_loader,
    );
    mgr.register_model(
        make_desc("larger-than-est", 1_000, vec![ModelCapability::Chat]),
        over_loader,
    );

    let l1 = mgr
        .acquire("smaller-than-est", AcquireOptions::default())
        .await?;
    assert_eq!(mgr.status().tracked_model_bytes, 400);
    assert_eq!(driver.current_allocated_bytes(), 400);

    let l2 = mgr
        .acquire("larger-than-est", AcquireOptions::default())
        .await?;
    assert_eq!(mgr.status().tracked_model_bytes, 2_900);
    assert_eq!(driver.current_allocated_bytes(), 2_900);

    drop(l1);
    drop(l2);
    assert_eq!(mgr.unload_all_idle().await, 2);
    assert_eq!(mgr.status().tracked_model_bytes, 0);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

// ===========================================================================
// B. Multi-Model Fault Isolation & Alias / Slot Hot-Swap (12 tests)
// ===========================================================================

#[tokio::test]
async fn hs09_fault_isolation_loader_error_on_a_leaves_b_serving_cleanly() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let bad_loader = Arc::new(
        ConfigurableLoader::new(1, Arc::clone(&driver))
            .with_mode(LoaderMode::Fail("corrupt safetensors header".to_owned())),
    );
    let good_loader = Arc::new(ConfigurableLoader::new(2, Arc::clone(&driver)));
    let mgr = ModelManager::new(driver.clone(), RuntimeConfig::default());
    mgr.register_model(
        make_desc("broken-a", 1_000, vec![ModelCapability::Chat]),
        bad_loader,
    );
    mgr.register_model(
        make_desc("healthy-b", 1_500, vec![ModelCapability::Embed]),
        good_loader,
    );

    let lease_b = mgr.acquire("healthy-b", AcquireOptions::default()).await?;
    let err_a = mgr.acquire("broken-a", AcquireOptions::default()).await;
    assert!(matches!(err_a, Err(RuntimeError::LoadFailed { ref id, .. }) if id == "broken-a"));

    // Model B continues serving concurrent leases undisturbed.
    let lease_b2 = mgr.acquire("healthy-b", AcquireOptions::default()).await?;
    let eng = lease_b2
        .downcast_ref::<VersionedModel>()
        .ok_or_else(|| anyhow::anyhow!("downcast B failed"))?;
    assert_eq!(eng.version, 2);
    assert_eq!(driver.current_allocated_bytes(), 1_500);
    drop(lease_b);
    drop(lease_b2);
    assert!(mgr.unload("healthy-b").await?);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn hs10_fault_isolation_loader_panic_on_a_leaves_b_and_c_unharmed() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let panic_loader = Arc::new(
        ConfigurableLoader::new(1, Arc::clone(&driver))
            .with_mode(LoaderMode::Panic("simulated kernel OOM panic".to_owned())),
    );
    let ok_loader = Arc::new(ConfigurableLoader::new(7, Arc::clone(&driver)));
    let mgr = ModelManager::new(driver.clone(), RuntimeConfig::default());
    mgr.register_model(
        make_desc("panic-a", 1_000, vec![ModelCapability::Video]),
        panic_loader,
    );
    mgr.register_model(
        make_desc("resident-b", 1_000, vec![ModelCapability::Chat]),
        ok_loader.clone(),
    );
    mgr.register_model(
        make_desc("cold-c", 1_000, vec![ModelCapability::Decide]),
        ok_loader,
    );

    let lease_b = mgr.acquire("resident-b", AcquireOptions::default()).await?;
    let res_a = mgr.acquire("panic-a", AcquireOptions::default()).await;
    assert!(matches!(res_a, Err(RuntimeError::LoadFailed { ref id, .. }) if id == "panic-a"));

    // Cold load of C and existing lease B both remain completely healthy.
    let lease_c = mgr.acquire("cold-c", AcquireOptions::default()).await?;
    assert_eq!(lease_b.model_id(), "resident-b");
    assert_eq!(lease_c.model_id(), "cold-c");
    assert_eq!(driver.current_allocated_bytes(), 2_000);
    drop(lease_b);
    drop(lease_c);
    assert_eq!(mgr.unload_all_idle().await, 2);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn hs11_fault_isolation_composite_mid_load_failure_releases_earlier_leases() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let ok_loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let fail_loader = Arc::new(
        ConfigurableLoader::new(2, Arc::clone(&driver))
            .with_mode(LoaderMode::Fail("disk read error".to_owned())),
    );
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(10_000),
            ..RuntimeConfig::default()
        },
    );
    mgr.register_model(
        make_desc("comp-a", 1_000, vec![ModelCapability::TurnDetection]),
        ok_loader,
    );
    mgr.register_model(
        make_desc("comp-b-fail", 1_000, vec![ModelCapability::Tts]),
        fail_loader,
    );

    let err = mgr
        .acquire_composite(&["comp-a", "comp-b-fail"], AcquireOptions::default())
        .await;
    assert!(matches!(err, Err(RuntimeError::LoadFailed { ref id, .. }) if id == "comp-b-fail"));

    // Lease acquired for `comp-a` must have been cleanly released on error unwinding.
    let snap_a = mgr
        .list_models()
        .into_iter()
        .find(|m| m.descriptor.id == "comp-a")
        .ok_or_else(|| anyhow::anyhow!("missing comp-a"))?;
    assert_eq!(snap_a.active_leases, 0);
    assert!(mgr.unload("comp-a").await?);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn hs12_fault_isolation_composite_mid_load_panic_releases_earlier_leases() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let ok_loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let panic_loader = Arc::new(
        ConfigurableLoader::new(2, Arc::clone(&driver))
            .with_mode(LoaderMode::Panic("composite worker panic".to_owned())),
    );
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(10_000),
            ..RuntimeConfig::default()
        },
    );
    mgr.register_model(
        make_desc("comp-ok", 1_200, vec![ModelCapability::Chat]),
        ok_loader,
    );
    mgr.register_model(
        make_desc("comp-panic", 1_200, vec![ModelCapability::Music]),
        panic_loader,
    );

    let err = mgr
        .acquire_composite(&["comp-ok", "comp-panic"], AcquireOptions::default())
        .await;
    assert!(matches!(err, Err(RuntimeError::LoadFailed { ref id, .. }) if id == "comp-panic"));
    assert!(mgr.unload("comp-ok").await?);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn hs13_hotswap_reregister_unloaded_slot_replaces_loader_and_resets_load_count() -> Result<()>
{
    let driver = Arc::new(CountingDriver::new(50_000));
    let v1_loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let v2_loader = Arc::new(ConfigurableLoader::new(2, Arc::clone(&driver)));
    let mgr = ModelManager::new(driver.clone(), RuntimeConfig::default());

    mgr.register_model(
        make_desc("alias-chat", 1_000, vec![ModelCapability::Chat]),
        v1_loader.clone(),
    );
    let l1 = mgr.acquire("alias-chat", AcquireOptions::default()).await?;
    assert_eq!(
        l1.downcast_ref::<VersionedModel>()
            .ok_or_else(|| anyhow::anyhow!("v1 downcast"))?
            .version,
        1
    );
    drop(l1);
    assert!(mgr.unload("alias-chat").await?);

    // Hot-swap the alias to v2 loader.
    let mut rx = mgr.subscribe_events();
    mgr.register_model(
        make_desc("alias-chat", 2_000, vec![ModelCapability::Chat]),
        v2_loader.clone(),
    );
    let l2 = mgr.acquire("alias-chat", AcquireOptions::default()).await?;
    assert_eq!(
        l2.downcast_ref::<VersionedModel>()
            .ok_or_else(|| anyhow::anyhow!("v2 downcast"))?
            .version,
        2
    );
    assert_eq!(driver.current_allocated_bytes(), 2_000);
    drop(l2);

    let snap = mgr
        .list_models()
        .into_iter()
        .find(|m| m.descriptor.id == "alias-chat")
        .ok_or_else(|| anyhow::anyhow!("missing alias"))?;
    assert_eq!(snap.load_count, 1);

    let ev1 = rx.recv().await?;
    assert!(matches!(
        ev1,
        RuntimeEvent::ModelLoading {
            first_load: true,
            estimated_bytes: 2_000,
            ..
        }
    ));
    assert!(mgr.unload("alias-chat").await?);
    assert_eq!(v1_loader.live_instances(), 0);
    assert_eq!(v2_loader.live_instances(), 0);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn hs14_hotswap_reregister_while_ready_serves_new_version_after_swap() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let v1_loader = Arc::new(ConfigurableLoader::new(10, Arc::clone(&driver)));
    let v2_loader = Arc::new(ConfigurableLoader::new(20, Arc::clone(&driver)));
    let mgr = ModelManager::new(driver.clone(), RuntimeConfig::default());

    mgr.register_model(
        make_desc("alias-embed", 1_000, vec![ModelCapability::Embed]),
        v1_loader.clone(),
    );
    let l1 = mgr
        .acquire("alias-embed", AcquireOptions::default())
        .await?;
    assert_eq!(v1_loader.live_instances(), 1);
    drop(l1);

    // Hot-swap directly over an idle Ready slot: old Arc<dyn LoadedModel> is dropped cleanly.
    mgr.register_model(
        make_desc("alias-embed", 1_500, vec![ModelCapability::Embed]),
        v2_loader.clone(),
    );
    assert_eq!(v1_loader.live_instances(), 0);
    assert_eq!(driver.current_allocated_bytes(), 0);

    let l2 = mgr
        .acquire("alias-embed", AcquireOptions::default())
        .await?;
    assert_eq!(
        l2.downcast_ref::<VersionedModel>()
            .ok_or_else(|| anyhow::anyhow!("v2 downcast"))?
            .version,
        20
    );
    assert_eq!(driver.current_allocated_bytes(), 1_500);
    drop(l2);
    assert!(mgr.unload("alias-embed").await?);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hs15_hotswap_concurrent_16_threads_reading_during_alias_swap_no_panic_or_leak()
-> Result<()> {
    let driver = Arc::new(CountingDriver::new(100_000));
    let v1 = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let v2 = Arc::new(ConfigurableLoader::new(2, Arc::clone(&driver)));
    let v3 = Arc::new(ConfigurableLoader::new(3, Arc::clone(&driver)));
    let stable = Arc::new(ConfigurableLoader::new(99, Arc::clone(&driver)));

    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(80_000),
            ..RuntimeConfig::default()
        },
    );
    mgr.register_model(
        make_desc("alias-route", 1_000, vec![ModelCapability::Decide]),
        v1.clone(),
    );
    mgr.register_model(
        make_desc("stable-model", 1_000, vec![ModelCapability::Chat]),
        stable.clone(),
    );

    let stop = Arc::new(AtomicBool::new(false));
    let mut readers = Vec::with_capacity(16);
    for tid in 0..16_usize {
        let m = mgr.clone();
        let stop_flag = Arc::clone(&stop);
        readers.push(tokio::spawn(async move {
            let mut served = 0_usize;
            while !stop_flag.load(Ordering::Relaxed) {
                let lease = m.acquire("alias-route", AcquireOptions::default()).await?;
                let eng = lease
                    .downcast_ref::<VersionedModel>()
                    .ok_or_else(|| anyhow::anyhow!("reader {tid} downcast failed"))?;
                assert!(matches!(eng.version, 1..=3));
                let _ = eng.infer(tid as u64);
                drop(lease);

                let stable_lease = m.acquire("stable-model", AcquireOptions::default()).await?;
                let s_eng = stable_lease
                    .downcast_ref::<VersionedModel>()
                    .ok_or_else(|| anyhow::anyhow!("stable downcast failed"))?;
                assert_eq!(s_eng.version, 99);
                drop(stable_lease);

                served += 1;
                if served >= 25 {
                    break;
                }
            }
            Ok::<usize, anyhow::Error>(served)
        }));
    }

    // Coordinator hot-swaps alias-route across v1 -> v2 -> v3 repeatedly while 16 readers hammer
    // it.
    let loaders = [v2.clone(), v3.clone(), v1.clone(), v2.clone(), v3.clone()];
    for (i, l) in loaders.into_iter().enumerate() {
        tokio::time::sleep(Duration::from_millis(2)).await;
        mgr.register_model(
            make_desc(
                "alias-route",
                1_000 + (i as u64) * 100,
                vec![ModelCapability::Decide],
            ),
            l,
        );
    }

    let mut total_served = 0_usize;
    for handle in readers {
        total_served += handle.await??;
    }
    stop.store(true, Ordering::Relaxed);
    assert!(total_served >= 16);

    let _ = mgr.unload_all_idle().await;
    assert_eq!(v1.live_instances(), 0);
    assert_eq!(v2.live_instances(), 0);
    assert_eq!(v3.live_instances(), 0);
    assert_eq!(stable.live_instances(), 0);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn hs16_hotswap_reregister_changes_capabilities_and_default_keep_alive() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let v1 = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let v2 = Arc::new(ConfigurableLoader::new(2, Arc::clone(&driver)));
    let mgr = ModelManager::new(driver.clone(), RuntimeConfig::default());

    let mut d1 = make_desc("poly-slot", 1_000, vec![ModelCapability::Chat]);
    d1.default_keep_alive_s = Some(600);
    mgr.register_model(d1, v1);

    let l1 = mgr.acquire("poly-slot", AcquireOptions::default()).await?;
    assert_eq!(l1.capabilities(), &[ModelCapability::Chat]);
    drop(l1);
    assert!(mgr.unload("poly-slot").await?);

    // Hot-swap to multi-capability + keep_alive=0.
    let mut d2 = make_desc(
        "poly-slot",
        1_200,
        vec![ModelCapability::Decide, ModelCapability::Embed],
    );
    d2.default_keep_alive_s = Some(0);
    mgr.register_model(d2, v2);

    let l2 = mgr.acquire("poly-slot", AcquireOptions::default()).await?;
    assert_eq!(
        l2.capabilities(),
        &[ModelCapability::Decide, ModelCapability::Embed]
    );
    drop(l2);
    assert!(wait_until_unloaded(&mgr, "poly-slot").await);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn hs17_hotswap_failed_v1_loader_replaced_by_healthy_v2_loader_recovers() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let bad = Arc::new(
        ConfigurableLoader::new(1, Arc::clone(&driver))
            .with_mode(LoaderMode::Fail("missing weight shard".to_owned())),
    );
    let good = Arc::new(ConfigurableLoader::new(2, Arc::clone(&driver)));
    let mgr = ModelManager::new(driver.clone(), RuntimeConfig::default());

    mgr.register_model(
        make_desc("repairable", 1_000, vec![ModelCapability::Asr]),
        bad,
    );
    assert!(matches!(
        mgr.acquire("repairable", AcquireOptions::default()).await,
        Err(RuntimeError::LoadFailed { .. })
    ));

    // Hot-swap to healthy v2 loader clears stale error and serves immediately.
    mgr.register_model(
        make_desc("repairable", 1_000, vec![ModelCapability::Asr]),
        good,
    );
    let lease = mgr.acquire("repairable", AcquireOptions::default()).await?;
    assert_eq!(
        lease
            .downcast_ref::<VersionedModel>()
            .ok_or_else(|| anyhow::anyhow!("downcast failed"))?
            .version,
        2
    );
    drop(lease);
    assert!(mgr.unload("repairable").await?);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hs18_multi_model_concurrent_independent_cold_loads_do_not_serialize() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let entered_slow = Arc::new(Notify::new());
    let release_slow = Arc::new(AtomicBool::new(false));
    let slow_loader = Arc::new(
        ConfigurableLoader::new(1, Arc::clone(&driver))
            .with_gate(Arc::clone(&entered_slow), Arc::clone(&release_slow)),
    );
    let fast_loader = Arc::new(ConfigurableLoader::new(2, Arc::clone(&driver)));

    let mgr = ModelManager::new(driver.clone(), RuntimeConfig::default());
    mgr.register_model(
        make_desc("slow-model", 1_000, vec![ModelCapability::Video]),
        slow_loader,
    );
    mgr.register_model(
        make_desc("fast-model", 1_000, vec![ModelCapability::Embed]),
        fast_loader,
    );

    let mgr_slow = mgr.clone();
    let slow_task = tokio::spawn(async move {
        mgr_slow
            .acquire("slow-model", AcquireOptions::default())
            .await
    });
    entered_slow.notified().await;

    // While `slow-model` is blocked in its loader, `fast-model` MUST load immediately!
    let fast_lease = tokio::time::timeout(
        Duration::from_millis(500),
        mgr.acquire("fast-model", AcquireOptions::default()),
    )
    .await??;
    assert_eq!(fast_lease.model_id(), "fast-model");

    // Release slow-model and verify both complete cleanly.
    release_slow.store(true, Ordering::SeqCst);
    let slow_lease = slow_task.await??;
    assert_eq!(slow_lease.model_id(), "slow-model");
    drop(fast_lease);
    drop(slow_lease);
    assert_eq!(mgr.unload_all_idle().await, 2);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn hs19_multi_model_downcast_type_safety_across_heterogeneous_engines() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let mgr = ModelManager::new(driver.clone(), RuntimeConfig::default());
    mgr.register_model(
        make_desc("engine-a", 1_000, vec![ModelCapability::Chat]),
        Arc::new(ConfigurableLoader::new(42, Arc::clone(&driver))),
    );
    mgr.register_model(
        make_desc("engine-b", 1_000, vec![ModelCapability::Svg]),
        Arc::new(AltEngineLoader {
            tag: "svg-vector",
            driver: Arc::clone(&driver),
        }),
    );

    let la = mgr.acquire("engine-a", AcquireOptions::default()).await?;
    let lb = mgr.acquire("engine-b", AcquireOptions::default()).await?;

    assert!(la.downcast_ref::<VersionedModel>().is_some());
    assert!(la.downcast_ref::<AltEngineModel>().is_none());
    assert!(lb.downcast_ref::<VersionedModel>().is_none());
    assert_eq!(
        lb.downcast_ref::<AltEngineModel>()
            .ok_or_else(|| anyhow::anyhow!("alt downcast"))?
            .tag,
        "svg-vector"
    );

    drop(la);
    drop(lb);
    assert_eq!(mgr.unload_all_idle().await, 2);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn hs20_hotswap_pin_flag_cleared_on_reregister_and_manual_unload() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(2_000),
            default_keep_alive: Duration::from_millis(15),
            watchdog_interval: Duration::from_millis(5),
        },
    );
    mgr.register_model(
        make_desc("pinned-slot", 1_500, vec![ModelCapability::Chat]),
        loader.clone(),
    );
    let lease = mgr
        .acquire(
            "pinned-slot",
            AcquireOptions {
                keep_alive: None,
                pin: true,
            },
        )
        .await?;
    drop(lease);

    // Hot-swap overwrites slot -> pinned must be cleared.
    mgr.register_model(
        make_desc("pinned-slot", 1_500, vec![ModelCapability::Chat]),
        loader,
    );
    let lease2 = mgr
        .acquire("pinned-slot", AcquireOptions::default())
        .await?;
    drop(lease2);
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(mgr.sweep_expired().await, 1);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

// ===========================================================================
// C. Graceful Shutdown & Cancellation Safety (10 tests)
// ===========================================================================

#[tokio::test]
async fn hs21_watchdog_start_tick_and_graceful_stop_idempotent_cycles() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(20_000),
            default_keep_alive: Duration::from_millis(15),
            watchdog_interval: Duration::from_millis(5),
        },
    );
    mgr.register_model(
        make_desc("wd-model", 1_000, vec![ModelCapability::Chat]),
        loader,
    );

    for _ in 0..5 {
        let wd = mgr.spawn_watchdog();
        let lease = mgr.acquire("wd-model", AcquireOptions::default()).await?;
        drop(lease);
        assert!(wait_until_unloaded(&mgr, "wd-model").await);
        wd.stop().await;
    }
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hs22_cancel_waiter_future_during_singleflight_does_not_wedge_leader_or_slot() -> Result<()>
{
    let driver = Arc::new(CountingDriver::new(50_000));
    let entered = Arc::new(Notify::new());
    let release = Arc::new(AtomicBool::new(false));
    let loader = Arc::new(
        ConfigurableLoader::new(1, Arc::clone(&driver))
            .with_gate(Arc::clone(&entered), Arc::clone(&release)),
    );
    let mgr = ModelManager::new(driver.clone(), RuntimeConfig::default());
    mgr.register_model(
        make_desc("sf-cancel", 2_000, vec![ModelCapability::Chat]),
        loader.clone(),
    );

    let m_leader = mgr.clone();
    let leader = tokio::spawn(async move {
        m_leader
            .acquire("sf-cancel", AcquireOptions::default())
            .await
    });
    entered.notified().await;

    // Waiter 1 enters singleflight wait and times out (future dropped!).
    let timed_out = tokio::time::timeout(
        Duration::from_millis(15),
        mgr.acquire("sf-cancel", AcquireOptions::default()),
    )
    .await;
    assert!(timed_out.is_err(), "waiter 1 should time out while blocked");

    // Release loader; leader finishes cleanly with exact active_leases == 1 (waiter 1 did NOT leak
    // a lease!).
    release.store(true, Ordering::SeqCst);
    let leader_lease = leader.await??;
    let snap = mgr
        .list_models()
        .into_iter()
        .find(|m| m.descriptor.id == "sf-cancel")
        .ok_or_else(|| anyhow::anyhow!("missing sf-cancel"))?;
    assert_eq!(snap.state, ModelState::Ready);
    assert_eq!(snap.active_leases, 1);
    assert_eq!(loader.load_calls(), 1);

    // Waiter 2 can still acquire cleanly.
    let waiter2 = mgr.acquire("sf-cancel", AcquireOptions::default()).await?;
    drop(waiter2);
    drop(leader_lease);
    assert!(mgr.unload("sf-cancel").await?);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hs23_cancel_multiple_waiters_during_singleflight_failure_leaves_slot_recoverable()
-> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let entered = Arc::new(Notify::new());
    let release = Arc::new(AtomicBool::new(false));
    let loader = Arc::new(
        ConfigurableLoader::new(1, Arc::clone(&driver))
            .with_gate(Arc::clone(&entered), Arc::clone(&release))
            .with_mode(LoaderMode::Fail("transient network failure".to_owned())),
    );
    let mgr = ModelManager::new(driver.clone(), RuntimeConfig::default());
    mgr.register_model(
        make_desc("sf-fail-cancel", 1_000, vec![ModelCapability::Chat]),
        loader.clone(),
    );

    let m_leader = mgr.clone();
    let leader = tokio::spawn(async move {
        m_leader
            .acquire("sf-fail-cancel", AcquireOptions::default())
            .await
    });
    entered.notified().await;

    // Two waiters that stay, two waiters that get aborted mid-wait.
    let m_w1 = mgr.clone();
    let w_stay1 = tokio::spawn(async move {
        m_w1.acquire("sf-fail-cancel", AcquireOptions::default())
            .await
    });
    let m_w2 = mgr.clone();
    let w_stay2 = tokio::spawn(async move {
        m_w2.acquire("sf-fail-cancel", AcquireOptions::default())
            .await
    });
    let m_a1 = mgr.clone();
    let w_abort1 = tokio::spawn(async move {
        m_a1.acquire("sf-fail-cancel", AcquireOptions::default())
            .await
    });
    let m_a2 = mgr.clone();
    let w_abort2 = tokio::spawn(async move {
        m_a2.acquire("sf-fail-cancel", AcquireOptions::default())
            .await
    });
    tokio::time::sleep(Duration::from_millis(10)).await;
    w_abort1.abort();
    w_abort2.abort();
    let _ = w_abort1.await;
    let _ = w_abort2.await;

    release.store(true, Ordering::SeqCst);
    assert!(matches!(
        leader.await?,
        Err(RuntimeError::LoadFailed { .. })
    ));
    assert!(matches!(
        w_stay1.await?,
        Err(RuntimeError::LoadFailed { .. })
    ));
    assert!(matches!(
        w_stay2.await?,
        Err(RuntimeError::LoadFailed { .. })
    ));

    // Switch loader to Ok and confirm full recovery.
    loader.set_mode(LoaderMode::Ok);
    let lease = mgr
        .acquire("sf-fail-cancel", AcquireOptions::default())
        .await?;
    drop(lease);
    assert!(mgr.unload("sf-fail-cancel").await?);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hs24_shutdown_drain_wait_for_active_leases_then_unload_all_idle() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let mgr = ModelManager::new(driver.clone(), RuntimeConfig::default());
    for id in ["drain-a", "drain-b", "drain-c"] {
        mgr.register_model(
            make_desc(id, 1_000, vec![ModelCapability::Chat]),
            loader.clone(),
        );
    }

    let barrier = Arc::new(Barrier::new(7));
    let release = Arc::new(Barrier::new(7));
    let mut workers = Vec::new();
    for i in 0..6_usize {
        let id = ["drain-a", "drain-b", "drain-c"][i % 3];
        let m = mgr.clone();
        let b = Arc::clone(&barrier);
        let r = Arc::clone(&release);
        workers.push(tokio::spawn(async move {
            let lease = m.acquire(id, AcquireOptions::default()).await?;
            b.wait().await;
            r.wait().await;
            drop(lease);
            Ok::<(), anyhow::Error>(())
        }));
    }

    barrier.wait().await;
    // While workers hold active leases, unload_all_idle must skip all 3 busy models.
    assert_eq!(mgr.unload_all_idle().await, 0);
    assert_eq!(driver.current_allocated_bytes(), 3_000);

    // Signal workers to finish, drain them, then cleanly unload everything.
    release.wait().await;
    for w in workers {
        w.await??;
    }
    assert_eq!(mgr.unload_all_idle().await, 3);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn hs25_drop_lease_outside_tokio_runtime_does_not_panic_even_with_keep_alive_zero()
-> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let mgr = ModelManager::new(driver.clone(), RuntimeConfig::default());
    mgr.register_model(
        make_desc("sync-drop", 1_000, vec![ModelCapability::Embed]),
        loader,
    );

    let lease = mgr
        .acquire(
            "sync-drop",
            AcquireOptions {
                keep_alive: Some(Duration::ZERO),
                pin: false,
            },
        )
        .await?;

    // Drop the lease on a plain std::thread with NO Tokio runtime context.
    let join = std::thread::spawn(move || {
        drop(lease);
    });
    join.join()
        .map_err(|_| anyhow::anyhow!("std::thread drop panicked"))?;

    // Active leases must be 0 so manual unload cleanly reclaims it.
    let snap = mgr
        .list_models()
        .into_iter()
        .find(|m| m.descriptor.id == "sync-drop")
        .ok_or_else(|| anyhow::anyhow!("missing sync-drop"))?;
    assert_eq!(snap.active_leases, 0);
    assert!(mgr.unload("sync-drop").await?);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn hs26_job_manager_cooperative_cancel_mid_worker_drains_cleanly() -> Result<()> {
    let jm = JobManager::new();
    let (rec, token) = jm.create(ModelCapability::Music, "ace-music");
    let atomic = token.as_atomic();
    let started = Arc::new(Notify::new());
    let started_clone = Arc::clone(&started);

    let jm_w = jm.clone();
    let id_w = rec.id.clone();
    let worker = tokio::spawn(async move {
        jm_w.update_progress(&id_w, JobState::Running, 0.1, "sampling")?;
        started_clone.notify_one();
        let mut ticks = 0_usize;
        while !atomic.load(Ordering::Relaxed) {
            ticks += 1;
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        // Late updates from draining worker must be silently ignored (terminal immutability).
        let after_prog = jm_w.update_progress(&id_w, JobState::Running, 0.9, "late")?;
        assert_eq!(after_prog.state, JobState::Cancelled);
        let after_comp = jm_w.complete(&id_w, Some("ghost-art".to_owned()))?;
        assert_eq!(after_comp.state, JobState::Cancelled);
        assert!(after_comp.artifact_id.is_none());
        Ok::<usize, anyhow::Error>(ticks)
    });

    started.notified().await;
    let cancelled = jm.cancel(&rec.id)?;
    assert_eq!(cancelled.state, JobState::Cancelled);
    assert!(token.is_cancelled());

    let _ticks = tokio::time::timeout(Duration::from_secs(2), worker).await???;
    assert_eq!(jm.get(&rec.id)?.state, JobState::Cancelled);
    Ok(())
}

#[test]
fn hs27_job_manager_cancel_after_completed_sets_flag_without_mutating_state_or_emitting_event()
-> Result<()> {
    let jm = JobManager::new();
    let (rec, token) = jm.create(ModelCapability::Tts, "voxcpm");
    let (_, mut rx) = jm.subscribe(&rec.id)?;

    let done = jm.complete(&rec.id, Some("art-123".to_owned()))?;
    assert_eq!(done.state, JobState::Completed);
    let ev = rx.try_recv()?;
    assert_eq!(ev.job.state, JobState::Completed);

    // Calling cancel after terminal state still sets cancel_flag, preserves Completed, emits no
    // event.
    let after = jm.cancel(&rec.id)?;
    assert_eq!(after.state, JobState::Completed);
    assert_eq!(after.artifact_id.as_deref(), Some("art-123"));
    assert!(token.is_cancelled());
    assert!(matches!(
        rx.try_recv(),
        Err(broadcast::error::TryRecvError::Empty)
    ));
    Ok(())
}

#[test]
fn hs28_job_manager_drop_all_subscribers_does_not_fail_updates_or_leak() -> Result<()> {
    let jm = JobManager::new();
    let (rec, _) = jm.create(ModelCapability::Svg, "unlimited-svg");
    let (_, rx1) = jm.subscribe(&rec.id)?;
    let (_, rx2) = jm.subscribe(&rec.id)?;
    drop(rx1);
    drop(rx2);

    jm.update_progress(&rec.id, JobState::LoadingModel, 0.1, "load")?;
    jm.update_progress(&rec.id, JobState::Running, 0.5, "trace")?;
    jm.patch_metadata(&rec.id, json!({"paths": 42}))?;
    let final_rec = jm.complete(&rec.id, None)?;
    assert_eq!(final_rec.state, JobState::Completed);
    Ok(())
}

#[tokio::test]
async fn hs29_runtime_event_broadcast_lag_recovery_and_multiple_subscribers() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let mgr = ModelManager::new(driver.clone(), RuntimeConfig::default());
    mgr.register_model(
        make_desc("burst-ev", 512, vec![ModelCapability::Chat]),
        loader,
    );

    let mut slow_rx = mgr.subscribe_events();
    let mut fast_rx = mgr.subscribe_events();
    let mut fast_seen = 0_usize;

    // Each cycle emits 3 events (Loading, Loaded, Unloaded); 100 cycles = 300 > 256 capacity.
    for _ in 0..100 {
        let lease = mgr.acquire("burst-ev", AcquireOptions::default()).await?;
        drop(lease);
        let _ = mgr.unload("burst-ev").await?;
        while fast_rx.try_recv().is_ok() {
            fast_seen += 1;
        }
    }
    assert_eq!(fast_seen, 300);

    // Slow subscriber observes Lagged, then cleanly recovers and receives new events.
    let first = slow_rx.recv().await;
    assert!(matches!(first, Err(broadcast::error::RecvError::Lagged(n)) if n > 0));
    while slow_rx.try_recv().is_ok() {}

    let lease = mgr.acquire("burst-ev", AcquireOptions::default()).await?;
    drop(lease);
    let ev = slow_rx.recv().await?;
    assert!(matches!(ev, RuntimeEvent::ModelLoading { .. }));
    assert!(mgr.unload("burst-ev").await?);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn hs30_drop_unpolled_acquire_future_leaves_slot_unloaded() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let mgr = ModelManager::new(driver.clone(), RuntimeConfig::default());
    mgr.register_model(
        make_desc("unpolled", 1_000, vec![ModelCapability::Chat]),
        loader.clone(),
    );

    let fut = mgr.acquire("unpolled", AcquireOptions::default());
    drop(fut);

    assert_eq!(loader.load_calls(), 0);
    assert_eq!(driver.current_allocated_bytes(), 0);
    let snap = mgr
        .list_models()
        .into_iter()
        .find(|m| m.descriptor.id == "unpolled")
        .ok_or_else(|| anyhow::anyhow!("missing unpolled"))?;
    assert_eq!(snap.state, ModelState::Unloaded);
    Ok(())
}

// ===========================================================================
// D. Adversarial Config, Path Security, Resource Limits & 16-Thread Contention (20 tests)
// ===========================================================================

#[test]
fn hs31_config_default_budget_is_78_percent_with_1gib_floor() {
    let small_driver = Arc::new(CountingDriver::new(100 * 1024 * 1024)); // 100 MiB
    let mgr_small = ModelManager::new(small_driver, RuntimeConfig::default());
    assert_eq!(mgr_small.status().memory_budget_bytes, 1024 * 1024 * 1024);

    let large_max: u64 = 64 * 1024 * 1024 * 1024; // 64 GiB
    let large_driver = Arc::new(CountingDriver::new(large_max));
    let mgr_large = ModelManager::new(large_driver, RuntimeConfig::default());
    assert_eq!(mgr_large.status().memory_budget_bytes, large_max * 78 / 100);
}

#[tokio::test]
async fn hs32_config_zero_budget_rejects_nonzero_model_allows_zero_byte_model() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(10_000));
    let loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let mgr = ModelManager::new(
        driver,
        RuntimeConfig {
            memory_budget_bytes: Some(0),
            ..RuntimeConfig::default()
        },
    );
    mgr.register_model(
        make_desc("one-byte", 1, vec![ModelCapability::Chat]),
        loader.clone(),
    );
    mgr.register_model(
        make_desc("zero-byte", 0, vec![ModelCapability::Decide]),
        loader,
    );

    let err = mgr.acquire("one-byte", AcquireOptions::default()).await;
    assert!(matches!(
        err,
        Err(RuntimeError::MemoryBudgetExceeded {
            needed_bytes: 1,
            budget_bytes: 0,
            ..
        })
    ));

    let lease = mgr.acquire("zero-byte", AcquireOptions::default()).await?;
    assert_eq!(lease.model_id(), "zero-byte");
    drop(lease);
    assert!(mgr.unload("zero-byte").await?);
    Ok(())
}

#[tokio::test]
async fn hs33_config_u64_max_budget_and_saturation_arithmetic_no_overflow() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(u64::MAX));
    let loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)).with_actual_bytes(64));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(u64::MAX),
            ..RuntimeConfig::default()
        },
    );
    mgr.register_model(
        make_desc("huge-est-a", u64::MAX / 2, vec![ModelCapability::Chat]),
        loader.clone(),
    );
    mgr.register_model(
        make_desc("huge-est-b", u64::MAX / 2, vec![ModelCapability::Chat]),
        loader,
    );

    let leases = mgr
        .acquire_composite(&["huge-est-a", "huge-est-b"], AcquireOptions::default())
        .await?;
    assert_eq!(leases.len(), 2);
    assert_eq!(mgr.status().tracked_model_bytes, 128);
    drop(leases);
    assert_eq!(mgr.unload_all_idle().await, 2);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[test]
fn hs34_config_device_kind_cpu_cuda_metal_status_serialization() -> Result<()> {
    let cpu = ModelManager::new(
        Arc::new(CountingDriver::with_kind(
            "CPU",
            DeviceKind::Cpu,
            None,
            1024,
        )),
        RuntimeConfig::default(),
    );
    let cpu_val = serde_json::to_value(cpu.status())?;
    assert_eq!(cpu_val["backend"], json!("cpu"));
    assert!(cpu_val.get("metalTier").is_none());

    let cuda = ModelManager::new(
        Arc::new(CountingDriver::with_kind(
            "RTX 5090",
            DeviceKind::Cuda,
            None,
            32 * 1024 * 1024 * 1024,
        )),
        RuntimeConfig::default(),
    );
    let cuda_val = serde_json::to_value(cuda.status())?;
    assert_eq!(cuda_val["backend"], json!("cuda"));
    assert_eq!(cuda_val["deviceName"], json!("RTX 5090"));
    assert!(cuda_val.get("metalTier").is_none());

    let metal = ModelManager::new(
        Arc::new(CountingDriver::with_kind(
            "Apple M4 Max",
            DeviceKind::Metal,
            Some(MetalTier::Metal4),
            48 * 1024 * 1024 * 1024,
        )),
        RuntimeConfig::default(),
    );
    let metal_val = serde_json::to_value(metal.status())?;
    assert_eq!(metal_val["backend"], json!("metal"));
    assert_eq!(metal_val["metalTier"], json!("metal4"));
    Ok(())
}

#[tokio::test]
async fn hs35_acquire_unknown_and_adversarial_model_ids_return_not_found() {
    let driver = Arc::new(CountingDriver::new(10_000));
    let mgr = ModelManager::new(driver, RuntimeConfig::default());
    let long_id = "x".repeat(4096);
    let adversarial = [
        "",
        "../etc/passwd",
        "model\0null",
        "a\\..\\b",
        "模型🚀",
        long_id.as_str(),
    ];

    for bad in adversarial {
        assert!(matches!(
            mgr.acquire(bad, AcquireOptions::default()).await,
            Err(RuntimeError::ModelNotFound(_))
        ));
        assert!(matches!(
            mgr.preload(bad, AcquireOptions::default()).await,
            Err(RuntimeError::ModelNotFound(_))
        ));
        assert!(matches!(
            mgr.unload(bad).await,
            Err(RuntimeError::ModelNotFound(_))
        ));
        assert!(matches!(
            mgr.acquire_composite(&[bad], AcquireOptions::default())
                .await,
            Err(RuntimeError::ModelNotFound(_))
        ));
        assert!(mgr.try_acquire_if_ready(bad).is_none());
    }
}

#[tokio::test]
async fn hs36_acquire_composite_empty_and_duplicate_ids_semantics() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(1_000),
            ..RuntimeConfig::default()
        },
    );
    mgr.register_model(
        make_desc("dup-m", 900, vec![ModelCapability::Chat]),
        loader.clone(),
    );

    let empty = mgr
        .acquire_composite(&[], AcquireOptions::default())
        .await?;
    assert!(empty.is_empty());

    // Requesting same 900B model 3x under 1,000B budget must deduplicate budget accounting!
    let leases = mgr
        .acquire_composite(&["dup-m", "dup-m", "dup-m"], AcquireOptions::default())
        .await?;
    assert_eq!(leases.len(), 3);
    assert_eq!(loader.load_calls(), 1);
    let snap = mgr
        .list_models()
        .into_iter()
        .find(|m| m.descriptor.id == "dup-m")
        .ok_or_else(|| anyhow::anyhow!("missing dup-m"))?;
    assert_eq!(snap.active_leases, 3);

    drop(leases);
    assert!(mgr.unload("dup-m").await?);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn hs37_acquire_composite_unknown_second_id_fails_before_loading_first() {
    let driver = Arc::new(CountingDriver::new(50_000));
    let loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let mgr = ModelManager::new(driver.clone(), RuntimeConfig::default());
    mgr.register_model(
        make_desc("cold-valid", 1_000, vec![ModelCapability::Chat]),
        loader.clone(),
    );

    let err = mgr
        .acquire_composite(&["cold-valid", "does-not-exist"], AcquireOptions::default())
        .await;
    assert!(matches!(err, Err(RuntimeError::ModelNotFound(ref id)) if id == "does-not-exist"));
    assert_eq!(loader.load_calls(), 0, "first model must not be loaded");
    assert_eq!(driver.current_allocated_bytes(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hs38_unload_while_loading_returns_model_busy() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let entered = Arc::new(Notify::new());
    let release = Arc::new(AtomicBool::new(false));
    let loader = Arc::new(
        ConfigurableLoader::new(1, Arc::clone(&driver))
            .with_gate(Arc::clone(&entered), Arc::clone(&release)),
    );
    let mgr = ModelManager::new(driver.clone(), RuntimeConfig::default());
    mgr.register_model(
        make_desc("loading-now", 1_000, vec![ModelCapability::Chat]),
        loader,
    );

    let m2 = mgr.clone();
    let task =
        tokio::spawn(async move { m2.acquire("loading-now", AcquireOptions::default()).await });
    entered.notified().await;

    let unload_res = mgr.unload("loading-now").await;
    assert!(matches!(
        unload_res,
        Err(RuntimeError::ModelBusy { ref id, active_leases }) if id == "loading-now" && active_leases >= 1
    ));

    release.store(true, Ordering::SeqCst);
    let lease = task.await??;
    drop(lease);
    assert!(mgr.unload("loading-now").await?);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn hs39_unload_nonexistent_and_already_unloaded_semantics() -> Result<()> {
    let driver = Arc::new(CountingDriver::new(50_000));
    let loader = Arc::new(ConfigurableLoader::new(1, Arc::clone(&driver)));
    let mgr = ModelManager::new(driver.clone(), RuntimeConfig::default());
    mgr.register_model(
        make_desc("idle-cold", 1_000, vec![ModelCapability::Chat]),
        loader,
    );

    let mut rx = mgr.subscribe_events();
    assert!(matches!(
        mgr.unload("nonexistent").await,
        Err(RuntimeError::ModelNotFound(_))
    ));
    assert!(!mgr.unload("idle-cold").await?);
    assert_eq!(driver.reclaim_count(), 0);
    assert!(matches!(
        rx.try_recv(),
        Err(broadcast::error::TryRecvError::Empty)
    ));
    Ok(())
}

#[tokio::test]
async fn hs40_artifact_store_cwe22_traversal_matrix_get_get_async_delete() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = ArtifactStore::open(tmp.path())?;
    let hostile_ids = [
        "",
        "   ",
        "../tensa.sqlite3",
        "a/../../b",
        "/etc/passwd",
        "..\\evil",
        "00000000-0000-0000-0000-000000000000/../x",
        "abc\0def",
        "00000000-0000-0000-0000-000000000000", // valid UUID v0, absent
    ];

    for bad in hostile_ids {
        assert!(matches!(
            store.get(bad),
            Err(RuntimeError::ArtifactNotFound(_))
        ));
        assert!(matches!(
            store.get_async(bad).await,
            Err(RuntimeError::ArtifactNotFound(_))
        ));
        assert!(matches!(
            store.delete(bad).await,
            Err(RuntimeError::ArtifactNotFound(_))
        ));
    }
    Ok(())
}

#[tokio::test]
async fn hs41_artifact_store_extension_sanitization_normalization_and_rejection_matrix()
-> Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = ArtifactStore::open(tmp.path())?;

    // Valid extensions are normalized (trimmed, leading dots stripped, lowercased).
    for (raw, expected) in [
        (".WAV", "wav"),
        ("  Mp4 ", "mp4"),
        ("...svg", "svg"),
        ("a123456789012345", "a123456789012345"), // 16 chars
    ] {
        let meta = store
            .put_bytes(
                ModelCapability::Tts,
                "m",
                "application/octet-stream",
                raw,
                "norm",
                b"ok",
            )
            .await?;
        assert_eq!(meta.extension, expected);
    }

    // Hostile or malformed extensions must be rejected cleanly.
    let bad_exts = [
        "",
        "...",
        "   ",
        "a1234567890123456", // 17 chars > 16 limit
        "wav/../../x",
        "svg\\evil",
        "png\0jpg",
        "tar.gz",
        "a b",
        "a-b",
        "a_b",
        "日本語",
    ];
    for bad in bad_exts {
        let err = store
            .put_bytes(
                ModelCapability::Tts,
                "m",
                "application/octet-stream",
                bad,
                "bad",
                b"x",
            )
            .await;
        assert!(
            matches!(err, Err(RuntimeError::InvalidArgument(_))),
            "extension `{bad}` should have been rejected"
        );
    }
    Ok(())
}

#[tokio::test]
async fn hs42_artifact_store_delete_when_blob_missing_on_disk_still_cleans_sqlite() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = ArtifactStore::open(tmp.path())?;
    let meta = store
        .put_bytes(
            ModelCapability::Image,
            "flux",
            "image/png",
            "png",
            "vanished blob",
            b"PNGDATA",
        )
        .await?;
    let (_, path) = store.get(&meta.id)?;
    tokio::fs::remove_file(&path).await?;
    assert!(!path.exists());

    // Delete must still succeed and remove SQLite metadata row.
    store.delete(&meta.id).await?;
    assert!(matches!(
        store.get(&meta.id),
        Err(RuntimeError::ArtifactNotFound(_))
    ));
    assert!(store.list_history(None, 10)?.is_empty());
    Ok(())
}

#[tokio::test]
async fn hs43_artifact_store_corrupt_metadata_json_in_sqlite_degrades_gracefully_to_none()
-> Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = ArtifactStore::open(tmp.path())?;
    let meta = store
        .put_bytes_with_metadata(
            ModelCapability::Chat,
            "qwen4",
            "text/plain",
            "txt",
            "corrupt meta",
            b"hello",
            Some(json!({"ok": true})),
        )
        .await?;

    // Corrupt metadata_json directly in SQLite.
    let conn = Connection::open(tmp.path().join("tensa.sqlite3"))?;
    conn.execute(
        "UPDATE artifacts SET metadata_json = '{broken json' WHERE id = ?1",
        [&meta.id],
    )?;
    drop(conn);

    let (fetched, _) = store.get(&meta.id)?;
    assert_eq!(fetched.id, meta.id);
    assert!(fetched.metadata.is_none());
    let hist = store.list_history(Some(ModelCapability::Chat), 10)?;
    assert_eq!(hist.len(), 1);
    assert!(hist[0].artifact.metadata.is_none());
    Ok(())
}

#[tokio::test]
async fn hs44_artifact_store_all_11_capabilities_roundtrip_and_unknown_capability_fallback()
-> Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = ArtifactStore::open(tmp.path())?;
    let all_caps = [
        ModelCapability::Chat,
        ModelCapability::Tts,
        ModelCapability::Asr,
        ModelCapability::Music,
        ModelCapability::Video,
        ModelCapability::Image,
        ModelCapability::Svg,
        ModelCapability::TurnDetection,
        ModelCapability::Realtime,
        ModelCapability::Decide,
        ModelCapability::Embed,
    ];

    for cap in all_caps {
        store
            .put_bytes(
                cap,
                "m",
                "application/octet-stream",
                "bin",
                cap.as_str(),
                cap.as_str().as_bytes(),
            )
            .await?;
    }

    for cap in all_caps {
        let rows = store.list_history(Some(cap), 50)?;
        assert_eq!(rows.len(), 1, "cap {:?} count", cap);
        assert_eq!(rows[0].artifact.capability, cap);
    }

    // Insert an unrecognized capability directly in SQLite -> falls back cleanly to Chat.
    let fake_id = uuid::Uuid::new_v4().to_string();
    let conn = Connection::open(tmp.path().join("tensa.sqlite3"))?;
    conn.execute(
        "INSERT INTO artifacts (id, capability, model_id, mime_type, extension, size_bytes, \
         title, created_at_unix_s, metadata_json) VALUES (?1, 'future-cap', 'm', 'text/plain', \
         'txt', 1, 't', 100, NULL)",
        [&fake_id],
    )?;
    drop(conn);

    let (fetched, _) = store.get(&fake_id)?;
    assert_eq!(fetched.capability, ModelCapability::Chat);
    Ok(())
}

#[tokio::test]
async fn hs45_artifact_store_history_limit_zero_and_oversized_clamping() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = ArtifactStore::open(tmp.path())?;
    for i in 0..3 {
        store
            .put_bytes(
                ModelCapability::Chat,
                "m",
                "text/plain",
                "txt",
                &format!("item-{i}"),
                b"x",
            )
            .await?;
    }

    assert_eq!(store.list_history(None, 0)?.len(), 1);
    assert_eq!(store.list_history(None, usize::MAX)?.len(), 3);
    assert_eq!(store.list_history_async(None, 0).await?.len(), 1);
    assert_eq!(store.list_history_async(None, 9999).await?.len(), 3);
    Ok(())
}

#[tokio::test]
async fn hs46_artifact_store_open_fails_cleanly_when_root_is_regular_file() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let file_path = tmp.path().join("not_a_dir");
    tokio::fs::write(&file_path, b"regular file").await?;
    let err = ArtifactStore::open(&file_path);
    assert!(matches!(err, Err(RuntimeError::Io(_))));
    assert_eq!(ArtifactStore::open(tmp.path())?.root_dir(), tmp.path());
    Ok(())
}

#[test]
fn hs47_job_manager_progress_clamping_and_metadata_object_vs_scalar_merge() -> Result<()> {
    let jm = JobManager::new();
    let (rec, _) = jm.create(ModelCapability::Video, "ltx-2");

    let low = jm.update_progress(&rec.id, JobState::Running, -10.0, "neg")?;
    assert!((low.progress - 0.0).abs() < 1e-6);
    let high = jm.update_progress(&rec.id, JobState::Running, 99.0, "over")?;
    assert!((high.progress - 1.0).abs() < 1e-6);
    let inf = jm.update_progress(&rec.id, JobState::Running, f32::INFINITY, "inf")?;
    assert!((inf.progress - 1.0).abs() < 1e-6);
    let ninf = jm.update_progress(&rec.id, JobState::Running, f32::NEG_INFINITY, "ninf")?;
    assert!((ninf.progress - 0.0).abs() < 1e-6);

    // Object + Object merges keys.
    jm.patch_metadata(&rec.id, json!({"a": 1, "b": 2}))?;
    let merged = jm.patch_metadata(&rec.id, json!({"b": 20, "c": 3}))?;
    assert_eq!(merged.metadata, Some(json!({"a": 1, "b": 20, "c": 3})));

    // Object + Scalar replaces slot cleanly; Scalar + Object replaces slot cleanly.
    let scalar = jm.patch_metadata(&rec.id, json!(["raw", "array"]))?;
    assert_eq!(scalar.metadata, Some(json!(["raw", "array"])));
    let back_obj = jm.patch_metadata(&rec.id, json!({"restored": true}))?;
    assert_eq!(back_obj.metadata, Some(json!({"restored": true})));

    // Patching metadata on a terminal job is a no-op.
    let failed = jm.fail(&rec.id, "boom")?;
    assert_eq!(failed.state, JobState::Failed);
    let after = jm.patch_metadata(&rec.id, json!({"mutated": true}))?;
    assert_eq!(after.metadata, Some(json!({"restored": true})));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hs48_job_manager_16_thread_concurrent_create_update_patch_cancel_list() -> Result<()> {
    let jm = JobManager::new();
    let mut handles = Vec::with_capacity(16);

    for tid in 0..16_usize {
        let j = jm.clone();
        handles.push(tokio::spawn(async move {
            for iter in 0..10_usize {
                let (rec, _tok) = j.create(ModelCapability::Decide, format!("m-{tid}"));
                let _ = j.subscribe(&rec.id)?;
                j.update_progress_with_meta(
                    &rec.id,
                    JobState::Running,
                    0.5,
                    "exec",
                    Some(json!({"tid": tid, "iter": iter})),
                )?;
                j.patch_metadata(&rec.id, json!({"extra": true}))?;
                match (tid + iter) % 3 {
                    0 => {
                        j.complete(&rec.id, Some(format!("art-{tid}-{iter}")))?;
                    }
                    1 => {
                        j.fail(&rec.id, "synthetic error")?;
                    }
                    _ => {
                        j.cancel(&rec.id)?;
                    }
                }
                let final_rec = j.get(&rec.id)?;
                assert!(final_rec.state.is_terminal());
                let _ = j.list();
            }
            Ok::<(), anyhow::Error>(())
        }));
    }

    for h in handles {
        h.await??;
    }
    let all = jm.list();
    assert_eq!(all.len(), 160);
    assert!(all.iter().all(|r| r.state.is_terminal()));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hs49_model_manager_16_thread_read_write_contention_status_list_acquire_unload()
-> Result<()> {
    let driver = Arc::new(CountingDriver::new(100_000));
    let loader = Arc::new(
        ConfigurableLoader::new(1, Arc::clone(&driver)).with_delay(Duration::from_millis(1)),
    );
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(3_000),
            default_keep_alive: Duration::from_millis(5),
            watchdog_interval: Duration::from_millis(5),
        },
    );
    let ids = ["c0", "c1", "c2", "c3", "c4", "c5"];
    for id in ids {
        let mut d = make_desc(id, 1_000, vec![ModelCapability::Chat]);
        d.source_path = Some(PathBuf::from(format!("/models/{id}")));
        mgr.register_model(d, loader.clone());
    }

    let mut handles = Vec::with_capacity(16);
    for tid in 0..16_usize {
        let m = mgr.clone();
        handles.push(tokio::spawn(async move {
            for step in 0..12_usize {
                let id = ids[(tid + step) % ids.len()];
                match (tid + step) % 5 {
                    0 | 1 => {
                        if let Ok(lease) = m.acquire(id, AcquireOptions::default()).await {
                            let _ = lease.downcast_ref::<VersionedModel>();
                            tokio::task::yield_now().await;
                            drop(lease);
                        }
                    }
                    2 => {
                        if let Some(lease) = m.try_acquire_if_ready(id) {
                            drop(lease);
                        }
                    }
                    3 => {
                        let _ = m.unload(id).await;
                    }
                    _ => {
                        let st = m.status();
                        assert!(st.loaded_models <= st.registered_models);
                        let _ = m.list_models();
                        let _ = m.sweep_expired().await;
                    }
                }
            }
            Ok::<(), anyhow::Error>(())
        }));
    }

    for h in handles {
        h.await??;
    }

    let _ = mgr.unload_all_idle().await;
    assert_eq!(driver.current_allocated_bytes(), 0);
    assert_eq!(loader.live_instances(), 0);
    assert_eq!(mgr.status().loaded_models, 0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hs50_artifact_store_16_task_concurrent_put_get_async_list_async_delete() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = ArtifactStore::open(tmp.path())?;
    let mut handles = Vec::with_capacity(16);

    for tid in 0..16_usize {
        let s = store.clone();
        handles.push(tokio::spawn(async move {
            for iter in 0..6_usize {
                let body = format!("t{tid}-i{iter}-payload");
                let meta = s
                    .put_bytes_with_metadata(
                        ModelCapability::Decide,
                        "strands-e2b",
                        "application/json",
                        "json",
                        &format!("t{tid}-{iter}"),
                        body.as_bytes(),
                        Some(json!({"tid": tid, "iter": iter})),
                    )
                    .await?;
                let (got, path) = s.get_async(&meta.id).await?;
                assert_eq!(got.id, meta.id);
                assert_eq!(tokio::fs::read(&path).await?, body.as_bytes());
                let _ = s
                    .list_history_async(Some(ModelCapability::Decide), 20)
                    .await?;
                if iter % 2 == 0 {
                    s.delete(&meta.id).await?;
                }
            }
            Ok::<(), anyhow::Error>(())
        }));
    }

    for h in handles {
        h.await??;
    }

    // Half of 96 artifacts deleted -> exactly 48 rows in SQLite and 48 blobs on disk.
    let remaining = store.list_history_async(None, 200).await?;
    assert_eq!(remaining.len(), 48);
    let mut disk_count = 0_usize;
    let mut rd = tokio::fs::read_dir(tmp.path().join("artifacts")).await?;
    while rd.next_entry().await?.is_some() {
        disk_count += 1;
    }
    assert_eq!(disk_count, 48);
    Ok(())
}
