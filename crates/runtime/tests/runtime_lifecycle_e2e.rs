//! End-to-End Runtime Lifecycle Test Suite for `tensa-runtime`.
//!
//! Strictly orthogonal, deterministic, zero-network E2E coverage across:
//! - [`ModelManager`]: zero-byte boot, lazy load, cache reuse, singleflight deduplication &
//!   failure/panic rollback, true-LRU eviction, active-lease & pin protection, idle-TTL watchdog &
//!   `keep_alive=0`, explicit unload/reload, `unload_all_idle`, atomic composite acquire, and
//!   multi-capability event streaming.
//! - [`JobManager`]: full state machine (`Queued -> LoadingModel -> Running -> Completed | Failed |
//!   Cancelled`), progress clamping, cooperative cancellation tokens, terminal immutability,
//!   metadata merging, SSE broadcast ordering, concurrent races, and JSON wire contract.
//! - [`ArtifactStore`]: byte/MIME/metadata roundtrip, path-traversal/NUL/extension injection
//!   defense, capability history filtering & limit clamping, symmetric SQLite+disk deletion,
//!   cross-ID isolation & reopen persistence, automatic legacy DB schema migration, empty/large
//!   payloads, and concurrent WAL safety.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::{
    any::Any,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use tensa_core::{DeviceKind, MetalTier};
use tensa_runtime::{
    AcquireOptions, ArtifactStore, JobManager, JobRecord, JobState, LoadedModel, MemoryDriver,
    ModelCapability, ModelDescriptor, ModelLoader, ModelManager, ModelState, RuntimeConfig,
    RuntimeError, RuntimeEvent,
};
use uuid::Uuid;

// ===========================================================================
// Deterministic Test Doubles for MemoryDriver, LoadedModel, and ModelLoader
// ===========================================================================

#[derive(Debug)]
struct TestMemoryDriver {
    device_name: String,
    device_kind: DeviceKind,
    metal_tier: Option<MetalTier>,
    recommended_max_bytes: u64,
    allocated_bytes: Arc<AtomicU64>,
    reclaim_count: Arc<AtomicUsize>,
}

impl TestMemoryDriver {
    fn new(recommended_max_bytes: u64) -> Self {
        Self {
            device_name: "Deterministic Test GPU".to_owned(),
            device_kind: DeviceKind::Metal,
            metal_tier: Some(MetalTier::Metal4),
            recommended_max_bytes,
            allocated_bytes: Arc::new(AtomicU64::new(0)),
            reclaim_count: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn allocated_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.allocated_bytes)
    }

    fn reclaim_count(&self) -> usize {
        self.reclaim_count.load(Ordering::SeqCst)
    }
}

impl MemoryDriver for TestMemoryDriver {
    fn device_name(&self) -> String {
        self.device_name.clone()
    }

    fn device_kind(&self) -> DeviceKind {
        self.device_kind
    }

    fn metal_tier(&self) -> Option<MetalTier> {
        self.metal_tier
    }

    fn current_allocated_bytes(&self) -> u64 {
        self.allocated_bytes.load(Ordering::SeqCst)
    }

    fn recommended_max_working_set_bytes(&self) -> u64 {
        self.recommended_max_bytes
    }

    fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
        self.reclaim_count.fetch_add(1, Ordering::SeqCst);
        f();
    }
}

#[derive(Debug)]
struct TestLoadedModel {
    instance_seq: usize,
    model_id: String,
    bytes: u64,
    caps: Vec<ModelCapability>,
    allocated_bytes: Arc<AtomicU64>,
    drop_count: Arc<AtomicUsize>,
}

impl Drop for TestLoadedModel {
    fn drop(&mut self) {
        self.allocated_bytes.fetch_sub(self.bytes, Ordering::SeqCst);
        self.drop_count.fetch_add(1, Ordering::SeqCst);
    }
}

impl LoadedModel for TestLoadedModel {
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
enum LoadBehavior {
    Succeed,
    Fail(String),
    Panic(String),
}

#[derive(Debug)]
struct ConfigurableLoader {
    allocated_bytes: Arc<AtomicU64>,
    load_calls: Arc<AtomicUsize>,
    drop_count: Arc<AtomicUsize>,
    delay: Duration,
    actual_bytes_override: Option<u64>,
    behavior: Arc<Mutex<LoadBehavior>>,
}

impl ConfigurableLoader {
    fn new(allocated_bytes: Arc<AtomicU64>) -> Self {
        Self {
            allocated_bytes,
            load_calls: Arc::new(AtomicUsize::new(0)),
            drop_count: Arc::new(AtomicUsize::new(0)),
            delay: Duration::ZERO,
            actual_bytes_override: None,
            behavior: Arc::new(Mutex::new(LoadBehavior::Succeed)),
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

    fn set_behavior(&self, behavior: LoadBehavior) {
        *self.behavior.lock().unwrap() = behavior;
    }

    fn load_calls(&self) -> usize {
        self.load_calls.load(Ordering::SeqCst)
    }

    fn drop_count(&self) -> usize {
        self.drop_count.load(Ordering::SeqCst)
    }
}

impl ModelLoader for ConfigurableLoader {
    fn load(&self, desc: &ModelDescriptor) -> tensa_runtime::Result<Box<dyn LoadedModel>> {
        let seq = self.load_calls.fetch_add(1, Ordering::SeqCst) + 1;
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        let mode = self.behavior.lock().unwrap().clone();
        match mode {
            LoadBehavior::Succeed => {
                let bytes = self.actual_bytes_override.unwrap_or(desc.estimated_bytes);
                self.allocated_bytes.fetch_add(bytes, Ordering::SeqCst);
                Ok(Box::new(TestLoadedModel {
                    instance_seq: seq,
                    model_id: desc.id.clone(),
                    bytes,
                    caps: desc.capabilities.clone(),
                    allocated_bytes: Arc::clone(&self.allocated_bytes),
                    drop_count: Arc::clone(&self.drop_count),
                }))
            }
            LoadBehavior::Fail(reason) => Err(RuntimeError::LoadFailed {
                id: desc.id.clone(),
                reason,
            }),
            LoadBehavior::Panic(msg) => panic!("{msg}"),
        }
    }
}

fn descriptor(id: &str, bytes: u64, caps: Vec<ModelCapability>) -> ModelDescriptor {
    ModelDescriptor {
        id: id.to_owned(),
        family: "test-family".to_owned(),
        capabilities: caps,
        estimated_bytes: bytes,
        source_path: None,
        default_keep_alive_s: None,
    }
}

// ===========================================================================
// Group A: ModelManager Lifecycle, Singleflight, Eviction, Pinning, TTL (16)
// ===========================================================================

#[test]
fn test_manager_zero_byte_boot_and_catalog_metadata() {
    let driver = Arc::new(TestMemoryDriver::new(100 * 1024 * 1024 * 1024));
    let loader = Arc::new(ConfigurableLoader::new(driver.allocated_handle()));
    let manager = ModelManager::new(driver.clone(), RuntimeConfig::default());

    manager.register_model(
        descriptor("z-model", 2_000, vec![ModelCapability::Tts]),
        loader.clone(),
    );
    manager.register_model(
        descriptor("a-model", 1_000, vec![ModelCapability::Chat]),
        loader.clone(),
    );

    let status = manager.status();
    assert_eq!(status.device_name, "Deterministic Test GPU");
    assert_eq!(status.backend, "metal");
    assert_eq!(status.metal_tier.as_deref(), Some("metal4"));
    assert_eq!(status.loaded_models, 0);
    assert_eq!(status.registered_models, 2);
    assert_eq!(status.tracked_model_bytes, 0);
    assert_eq!(status.device_allocated_bytes, 0);
    // Default budget is 78% of recommended working set.
    assert_eq!(
        status.memory_budget_bytes,
        (100 * 1024 * 1024 * 1024_u64 * 78) / 100
    );
    assert_eq!(loader.load_calls(), 0);

    let list = manager.list_models();
    let ids: Vec<&str> = list.iter().map(|s| s.descriptor.id.as_str()).collect();
    assert_eq!(ids, vec!["a-model", "z-model"]);
    for snap in list {
        assert_eq!(snap.state, ModelState::Unloaded);
        assert_eq!(snap.allocated_bytes, 0);
        assert_eq!(snap.active_leases, 0);
        assert_eq!(snap.load_count, 0);
        assert!(snap.idle_seconds.is_none());
        assert!(snap.loaded_at_unix_s.is_none());
    }

    // Tiny recommended working set enforces a 1 GiB minimum default budget.
    let tiny_driver = Arc::new(TestMemoryDriver::new(64 * 1024));
    let tiny_mgr = ModelManager::new(tiny_driver, RuntimeConfig::default());
    assert_eq!(tiny_mgr.status().memory_budget_bytes, 1024 * 1024 * 1024);
}

#[tokio::test]
async fn test_manager_lazy_load_on_first_acquire_and_downcast() -> anyhow::Result<()> {
    let driver = Arc::new(TestMemoryDriver::new(64_000));
    let loader =
        Arc::new(ConfigurableLoader::new(driver.allocated_handle()).with_actual_bytes(4_500));
    let manager = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(20_000),
            ..RuntimeConfig::default()
        },
    );
    manager.register_model(
        descriptor(
            "chat-v1",
            5_000,
            vec![ModelCapability::Chat, ModelCapability::Decide],
        ),
        loader.clone(),
    );

    assert_eq!(loader.load_calls(), 0);
    let lease = manager
        .acquire("chat-v1", AcquireOptions::default())
        .await?;
    assert_eq!(loader.load_calls(), 1);
    assert_eq!(lease.model_id(), "chat-v1");
    assert_eq!(
        lease.capabilities(),
        &[ModelCapability::Chat, ModelCapability::Decide]
    );

    let concrete = lease
        .downcast_ref::<TestLoadedModel>()
        .expect("downcast to concrete TestLoadedModel must succeed");
    assert_eq!(concrete.model_id, "chat-v1");
    assert_eq!(concrete.instance_seq, 1);
    assert_eq!(lease.model().memory_bytes(), 4_500);

    let status = manager.status();
    assert_eq!(status.loaded_models, 1);
    assert_eq!(status.tracked_model_bytes, 4_500);
    assert_eq!(status.device_allocated_bytes, 4_500);

    let snap = &manager.list_models()[0];
    assert_eq!(snap.state, ModelState::Ready);
    assert_eq!(snap.active_leases, 1);
    assert_eq!(snap.load_count, 1);
    assert!(snap.idle_seconds.is_none());
    assert!(snap.loaded_at_unix_s.is_some());

    drop(lease);
    let after = &manager.list_models()[0];
    assert_eq!(after.active_leases, 0);
    assert!(after.idle_seconds.is_some());
    Ok(())
}

#[tokio::test]
async fn test_manager_cache_hit_reuses_resident_instance_and_tracks_leases() -> anyhow::Result<()> {
    let driver = Arc::new(TestMemoryDriver::new(64_000));
    let loader = Arc::new(ConfigurableLoader::new(driver.allocated_handle()));
    let manager = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(20_000),
            ..RuntimeConfig::default()
        },
    );
    manager.register_model(
        descriptor("asr-1", 3_000, vec![ModelCapability::Asr]),
        loader.clone(),
    );

    // try_acquire_if_ready must NOT trigger cold load on unloaded model.
    assert!(manager.try_acquire_if_ready("asr-1").is_none());
    assert_eq!(loader.load_calls(), 0);

    let l1 = manager.acquire("asr-1", AcquireOptions::default()).await?;
    let l2 = manager.acquire("asr-1", AcquireOptions::default()).await?;
    let l3 = manager
        .try_acquire_if_ready("asr-1")
        .expect("ready model must be acquirable via try_acquire_if_ready");

    assert_eq!(loader.load_calls(), 1);
    assert_eq!(
        l1.downcast_ref::<TestLoadedModel>().unwrap().instance_seq,
        1
    );
    assert_eq!(
        l2.downcast_ref::<TestLoadedModel>().unwrap().instance_seq,
        1
    );
    assert_eq!(
        l3.downcast_ref::<TestLoadedModel>().unwrap().instance_seq,
        1
    );
    assert_eq!(manager.list_models()[0].active_leases, 3);

    drop(l1);
    assert_eq!(manager.list_models()[0].active_leases, 2);
    drop(l2);
    drop(l3);
    assert_eq!(manager.list_models()[0].active_leases, 0);
    assert_eq!(loader.load_calls(), 1);
    Ok(())
}

#[tokio::test]
async fn test_manager_singleflight_concurrent_cold_load_deduplication() -> anyhow::Result<()> {
    let driver = Arc::new(TestMemoryDriver::new(64_000));
    let loader = Arc::new(
        ConfigurableLoader::new(driver.allocated_handle()).with_delay(Duration::from_millis(45)),
    );
    let manager = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(20_000),
            ..RuntimeConfig::default()
        },
    );
    manager.register_model(
        descriptor("shared-llm", 4_000, vec![ModelCapability::Chat]),
        loader.clone(),
    );

    let mut tasks = Vec::with_capacity(12);
    for _ in 0..12 {
        let mgr = manager.clone();
        tasks.push(tokio::spawn(async move {
            mgr.acquire("shared-llm", AcquireOptions::default()).await
        }));
    }

    let mut leases = Vec::with_capacity(12);
    for t in tasks {
        leases.push(t.await??);
    }

    assert_eq!(
        loader.load_calls(),
        1,
        "12 concurrent cold callers must coalesce into 1 load"
    );
    assert_eq!(driver.current_allocated_bytes(), 4_000);
    assert_eq!(manager.list_models()[0].active_leases, 12);
    for lease in &leases {
        assert_eq!(
            lease
                .downcast_ref::<TestLoadedModel>()
                .unwrap()
                .instance_seq,
            1
        );
    }
    drop(leases);
    assert_eq!(manager.list_models()[0].active_leases, 0);
    Ok(())
}

#[tokio::test]
async fn test_manager_singleflight_failure_propagates_to_all_waiters_and_allows_retry()
-> anyhow::Result<()> {
    let driver = Arc::new(TestMemoryDriver::new(64_000));
    let loader = Arc::new(
        ConfigurableLoader::new(driver.allocated_handle()).with_delay(Duration::from_millis(35)),
    );
    loader.set_behavior(LoadBehavior::Fail("corrupted safetensors shard".to_owned()));

    let manager = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(20_000),
            ..RuntimeConfig::default()
        },
    );
    manager.register_model(
        descriptor("flaky-model", 2_000, vec![ModelCapability::Chat]),
        loader.clone(),
    );

    let mut rx = manager.subscribe_events();
    let mut tasks = Vec::with_capacity(6);
    for _ in 0..6 {
        let mgr = manager.clone();
        tasks.push(tokio::spawn(async move {
            mgr.acquire("flaky-model", AcquireOptions::default()).await
        }));
    }

    for t in tasks {
        let res = t.await?;
        assert!(
            matches!(res, Err(RuntimeError::LoadFailed { ref id, ref reason }) if id == "flaky-model" && reason.contains("corrupted safetensors")),
            "every singleflight waiter must see LoadFailed, got {res:?}"
        );
    }

    assert_eq!(loader.load_calls(), 1);
    assert_eq!(driver.current_allocated_bytes(), 0);
    assert_eq!(manager.status().loaded_models, 0);
    let snap = &manager.list_models()[0];
    assert_eq!(snap.state, ModelState::Unloaded);
    assert_eq!(snap.allocated_bytes, 0);
    assert_eq!(snap.load_count, 0);
    assert!(snap.loading_started_at_unix_ms.is_none());

    let ev_loading = rx.recv().await?;
    let ev_failed = rx.recv().await?;
    assert!(matches!(
        ev_loading,
        RuntimeEvent::ModelLoading {
            first_load: true,
            ..
        }
    ));
    assert!(matches!(
        ev_failed,
        RuntimeEvent::ModelLoadFailed {
            first_load: true,
            ..
        }
    ));

    // Retry after loader recovers must succeed cleanly with zero ghost state.
    loader.set_behavior(LoadBehavior::Succeed);
    let lease = manager
        .acquire("flaky-model", AcquireOptions::default())
        .await?;
    assert_eq!(loader.load_calls(), 2);
    assert_eq!(driver.current_allocated_bytes(), 2_000);
    assert_eq!(manager.list_models()[0].load_count, 1);
    drop(lease);
    Ok(())
}

#[tokio::test]
async fn test_manager_loader_panic_recovers_cleanly_without_poisoning() -> anyhow::Result<()> {
    let driver = Arc::new(TestMemoryDriver::new(64_000));
    let loader = Arc::new(ConfigurableLoader::new(driver.allocated_handle()));
    loader.set_behavior(LoadBehavior::Panic("simulated shader panic".to_owned()));

    let manager = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(20_000),
            ..RuntimeConfig::default()
        },
    );
    manager.register_model(
        descriptor("panic-model", 1_500, vec![ModelCapability::Image]),
        loader.clone(),
    );

    let err = manager
        .acquire("panic-model", AcquireOptions::default())
        .await
        .expect_err("panicking loader must surface as LoadFailed");
    assert!(matches!(
        err,
        RuntimeError::LoadFailed { ref reason, .. } if reason.contains("panicked")
    ));
    assert_eq!(manager.list_models()[0].state, ModelState::Unloaded);
    assert_eq!(driver.current_allocated_bytes(), 0);

    loader.set_behavior(LoadBehavior::Succeed);
    let lease = manager
        .acquire("panic-model", AcquireOptions::default())
        .await?;
    assert_eq!(driver.current_allocated_bytes(), 1_500);
    drop(lease);
    Ok(())
}

#[tokio::test]
async fn test_manager_lru_eviction_evicts_oldest_idle_model_first() -> anyhow::Result<()> {
    let driver = Arc::new(TestMemoryDriver::new(64_000));
    let loader = Arc::new(ConfigurableLoader::new(driver.allocated_handle()));
    let manager = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(6_000),
            ..RuntimeConfig::default()
        },
    );
    manager.register_model(
        descriptor("m-a", 3_000, vec![ModelCapability::Chat]),
        loader.clone(),
    );
    manager.register_model(
        descriptor("m-b", 3_000, vec![ModelCapability::Tts]),
        loader.clone(),
    );
    manager.register_model(
        descriptor("m-c", 3_000, vec![ModelCapability::Asr]),
        loader.clone(),
    );

    // Load A, then B, then touch A again so B becomes the least-recently-used model.
    let la = manager.acquire("m-a", AcquireOptions::default()).await?;
    drop(la);
    tokio::time::sleep(Duration::from_millis(12)).await;
    let lb = manager.acquire("m-b", AcquireOptions::default()).await?;
    drop(lb);
    tokio::time::sleep(Duration::from_millis(12)).await;
    let la2 = manager.acquire("m-a", AcquireOptions::default()).await?;
    drop(la2);

    // Loading C (3000) with budget 6000 must evict B (LRU) while keeping A resident.
    let lc = manager.acquire("m-c", AcquireOptions::default()).await?;
    assert_eq!(driver.current_allocated_bytes(), 6_000);
    let states: Vec<(String, ModelState)> = manager
        .list_models()
        .into_iter()
        .map(|m| (m.descriptor.id, m.state))
        .collect();
    assert_eq!(
        states,
        vec![
            ("m-a".to_owned(), ModelState::Ready),
            ("m-b".to_owned(), ModelState::Unloaded),
            ("m-c".to_owned(), ModelState::Ready),
        ]
    );
    assert_eq!(loader.drop_count(), 1);
    drop(lc);
    Ok(())
}

#[tokio::test]
async fn test_manager_active_lease_protects_model_from_eviction_and_manual_unload()
-> anyhow::Result<()> {
    let driver = Arc::new(TestMemoryDriver::new(64_000));
    let loader = Arc::new(ConfigurableLoader::new(driver.allocated_handle()));
    let manager = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(5_000),
            ..RuntimeConfig::default()
        },
    );
    manager.register_model(
        descriptor("busy", 3_000, vec![ModelCapability::Chat]),
        loader.clone(),
    );
    manager.register_model(
        descriptor("next", 3_000, vec![ModelCapability::Video]),
        loader.clone(),
    );

    let lease = manager.acquire("busy", AcquireOptions::default()).await?;

    // Manual unload while leased must fail with ModelBusy.
    let unload_err = manager
        .unload("busy")
        .await
        .expect_err("leased model must reject manual unload");
    assert!(matches!(
        unload_err,
        RuntimeError::ModelBusy { ref id, active_leases: 1 } if id == "busy"
    ));

    // Acquiring another model exceeding budget must fail without evicting `busy`.
    let budget_err = manager
        .acquire("next", AcquireOptions::default())
        .await
        .expect_err("must reject when leased model consumes budget");
    assert!(matches!(
        budget_err,
        RuntimeError::MemoryBudgetExceeded {
            needed_bytes: 3_000,
            used_bytes: 3_000,
            budget_bytes: 5_000,
            retry_after_s: 5,
        }
    ));
    assert_eq!(driver.current_allocated_bytes(), 3_000);
    drop(lease);
    Ok(())
}

#[tokio::test]
async fn test_manager_pinned_model_survives_lru_eviction_and_ttl_sweep() -> anyhow::Result<()> {
    let driver = Arc::new(TestMemoryDriver::new(64_000));
    let loader = Arc::new(ConfigurableLoader::new(driver.allocated_handle()));
    let manager = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(4_000),
            default_keep_alive: Duration::from_millis(15),
            watchdog_interval: Duration::from_millis(10),
        },
    );
    manager.register_model(
        descriptor("pinned", 3_000, vec![ModelCapability::Chat]),
        loader.clone(),
    );
    manager.register_model(
        descriptor("challenger", 2_000, vec![ModelCapability::Music]),
        loader,
    );

    let lease = manager
        .acquire(
            "pinned",
            AcquireOptions {
                keep_alive: Some(Duration::from_millis(10)),
                pin: true,
            },
        )
        .await?;
    drop(lease);

    let snap = manager
        .list_models()
        .into_iter()
        .find(|m| m.descriptor.id == "pinned")
        .unwrap();
    assert!(snap.pinned);
    assert!(snap.keep_alive_s.is_none());

    // Wait past TTL -> sweep must NOT evict pinned model.
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(manager.sweep_expired().await, 0);
    assert_eq!(driver.current_allocated_bytes(), 3_000);

    // LRU pressure must NOT evict pinned model.
    let err = manager
        .acquire("challenger", AcquireOptions::default())
        .await
        .expect_err("pinned model must not be evicted by LRU");
    assert!(matches!(err, RuntimeError::MemoryBudgetExceeded { .. }));

    // Explicit unload clears pin and frees memory.
    assert!(manager.unload("pinned").await?);
    assert_eq!(driver.current_allocated_bytes(), 0);
    let unpinned = manager
        .list_models()
        .into_iter()
        .find(|m| m.descriptor.id == "pinned")
        .unwrap();
    assert!(!unpinned.pinned);
    assert_eq!(unpinned.state, ModelState::Unloaded);
    Ok(())
}

#[tokio::test]
async fn test_manager_idle_ttl_watchdog_and_sweep_expire_back_to_zero_bytes() -> anyhow::Result<()>
{
    let driver = Arc::new(TestMemoryDriver::new(64_000));
    let loader = Arc::new(ConfigurableLoader::new(driver.allocated_handle()));
    let manager = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(20_000),
            default_keep_alive: Duration::from_millis(30),
            watchdog_interval: Duration::from_millis(15),
        },
    );
    manager.register_model(
        descriptor("ephemeral", 2_500, vec![ModelCapability::Svg]),
        loader,
    );

    let watchdog = manager.spawn_watchdog();
    let lease = manager
        .acquire("ephemeral", AcquireOptions::default())
        .await?;
    assert_eq!(driver.current_allocated_bytes(), 2_500);
    drop(lease);

    // Wait for watchdog sweep to reclaim idle model back to 0 bytes.
    let mut reclaimed = false;
    for _ in 0..30 {
        if driver.current_allocated_bytes() == 0 {
            reclaimed = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    watchdog.stop().await;

    assert!(
        reclaimed,
        "watchdog must unload idle model after TTL expiry"
    );
    assert_eq!(manager.status().loaded_models, 0);
    assert_eq!(manager.status().tracked_model_bytes, 0);
    assert!(driver.reclaim_count() >= 1);
    Ok(())
}

#[tokio::test]
async fn test_manager_keep_alive_zero_unloads_immediately_on_lease_drop() -> anyhow::Result<()> {
    let driver = Arc::new(TestMemoryDriver::new(64_000));
    let loader = Arc::new(ConfigurableLoader::new(driver.allocated_handle()));
    let manager = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(20_000),
            default_keep_alive: Duration::from_secs(300),
            watchdog_interval: Duration::from_secs(60),
        },
    );
    manager.register_model(
        descriptor("oneshot", 1_800, vec![ModelCapability::Image]),
        loader,
    );

    let mut rx = manager.subscribe_events();
    let lease = manager
        .acquire(
            "oneshot",
            AcquireOptions {
                keep_alive: Some(Duration::ZERO),
                pin: false,
            },
        )
        .await?;
    assert_eq!(driver.current_allocated_bytes(), 1_800);
    let _ = rx.recv().await?; // ModelLoading
    let _ = rx.recv().await?; // ModelLoaded

    drop(lease);
    let ev = tokio::time::timeout(Duration::from_secs(1), rx.recv()).await??;
    assert!(matches!(
        ev,
        RuntimeEvent::ModelUnloaded {
            ref model_id,
            ref reason,
            device_allocated_bytes: 0,
        } if model_id == "oneshot" && reason == "keep_alive_zero"
    ));
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn test_manager_default_keep_alive_u64_max_never_expires_under_ttl() -> anyhow::Result<()> {
    let driver = Arc::new(TestMemoryDriver::new(64_000));
    let loader = Arc::new(ConfigurableLoader::new(driver.allocated_handle()));
    let manager = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(20_000),
            default_keep_alive: Duration::from_millis(10),
            watchdog_interval: Duration::from_millis(10),
        },
    );
    let mut desc = descriptor("forever", 1_000, vec![ModelCapability::TurnDetection]);
    desc.default_keep_alive_s = Some(u64::MAX);
    manager.register_model(desc, loader);

    let lease = manager
        .acquire("forever", AcquireOptions::default())
        .await?;
    drop(lease);
    assert!(manager.list_models()[0].keep_alive_s.is_none());

    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(manager.sweep_expired().await, 0);
    assert_eq!(driver.current_allocated_bytes(), 1_000);
    Ok(())
}

#[tokio::test]
async fn test_manager_explicit_unload_idempotent_and_clean_reload() -> anyhow::Result<()> {
    let driver = Arc::new(TestMemoryDriver::new(64_000));
    let loader = Arc::new(ConfigurableLoader::new(driver.allocated_handle()));
    let manager = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(20_000),
            ..RuntimeConfig::default()
        },
    );
    manager.register_model(
        descriptor("reloadable", 2_000, vec![ModelCapability::Chat]),
        loader.clone(),
    );

    assert!(matches!(
        manager.unload("missing-model").await,
        Err(RuntimeError::ModelNotFound(ref id)) if id == "missing-model"
    ));
    assert!(
        !manager.unload("reloadable").await?,
        "unloading already-unloaded returns Ok(false)"
    );

    let l1 = manager
        .acquire("reloadable", AcquireOptions::default())
        .await?;
    assert_eq!(
        l1.downcast_ref::<TestLoadedModel>().unwrap().instance_seq,
        1
    );
    drop(l1);

    assert!(manager.unload("reloadable").await?);
    assert!(!manager.unload("reloadable").await?);
    assert_eq!(driver.current_allocated_bytes(), 0);
    assert_eq!(driver.reclaim_count(), 1);
    assert_eq!(loader.drop_count(), 1);

    let l2 = manager
        .acquire("reloadable", AcquireOptions::default())
        .await?;
    assert_eq!(
        l2.downcast_ref::<TestLoadedModel>().unwrap().instance_seq,
        2
    );
    assert_eq!(manager.list_models()[0].load_count, 2);
    drop(l2);
    Ok(())
}

#[tokio::test]
async fn test_manager_unload_all_idle_skips_leased_and_reclaims_pinned_and_unpinned()
-> anyhow::Result<()> {
    let driver = Arc::new(TestMemoryDriver::new(64_000));
    let loader = Arc::new(ConfigurableLoader::new(driver.allocated_handle()));
    let manager = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(30_000),
            ..RuntimeConfig::default()
        },
    );
    manager.register_model(
        descriptor("m-leased", 1_000, vec![ModelCapability::Chat]),
        loader.clone(),
    );
    manager.register_model(
        descriptor("m-pinned", 2_000, vec![ModelCapability::Tts]),
        loader.clone(),
    );
    manager.register_model(
        descriptor("m-idle", 3_000, vec![ModelCapability::Asr]),
        loader.clone(),
    );
    manager.register_model(
        descriptor("m-cold", 4_000, vec![ModelCapability::Music]),
        loader,
    );

    let active = manager
        .acquire("m-leased", AcquireOptions::default())
        .await?;
    let pinned = manager
        .acquire(
            "m-pinned",
            AcquireOptions {
                keep_alive: None,
                pin: true,
            },
        )
        .await?;
    drop(pinned);
    let idle = manager.acquire("m-idle", AcquireOptions::default()).await?;
    drop(idle);

    assert_eq!(driver.current_allocated_bytes(), 6_000);
    let count = manager.unload_all_idle().await;
    assert_eq!(
        count, 2,
        "must unload both pinned-idle and unpinned-idle models"
    );
    assert_eq!(driver.current_allocated_bytes(), 1_000);
    assert_eq!(manager.status().loaded_models, 1);

    drop(active);
    assert_eq!(manager.unload_all_idle().await, 1);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn test_manager_composite_acquire_atomic_co_residency_and_precheck_rollback()
-> anyhow::Result<()> {
    let driver = Arc::new(TestMemoryDriver::new(64_000));
    let loader = Arc::new(ConfigurableLoader::new(driver.allocated_handle()));
    let manager = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(4_000),
            ..RuntimeConfig::default()
        },
    );
    manager.register_model(
        descriptor("atd", 1_000, vec![ModelCapability::TurnDetection]),
        loader.clone(),
    );
    manager.register_model(
        descriptor("thinker", 2_000, vec![ModelCapability::Realtime]),
        loader.clone(),
    );
    manager.register_model(
        descriptor("tts", 1_000, vec![ModelCapability::Tts]),
        loader.clone(),
    );
    manager.register_model(
        descriptor("unrelated", 2_500, vec![ModelCapability::Video]),
        loader.clone(),
    );

    // Empty slice is a no-op.
    assert!(
        manager
            .acquire_composite(&[], AcquireOptions::default())
            .await?
            .is_empty()
    );

    // Unknown ID fails BEFORE loading earlier models in slice.
    let not_found = manager
        .acquire_composite(&["atd", "does-not-exist"], AcquireOptions::default())
        .await;
    assert!(matches!(not_found, Err(RuntimeError::ModelNotFound(_))));
    assert_eq!(loader.load_calls(), 0);

    // Load unrelated idle model (2500B), then acquire_composite for atd + thinker + tts (4000B)
    // with duplicate "atd" entry -> must deduplicate budget, evict unrelated, and co-reside all 3.
    let u = manager
        .acquire("unrelated", AcquireOptions::default())
        .await?;
    drop(u);
    let leases = manager
        .acquire_composite(&["atd", "thinker", "tts", "atd"], AcquireOptions::default())
        .await?;
    assert_eq!(leases.len(), 4);
    assert_eq!(driver.current_allocated_bytes(), 4_000);
    assert_eq!(manager.status().loaded_models, 3);

    // While all 3 are leased (4000B), requesting unrelated (2500B) fails precheck with 0 extra
    // loads.
    let loads_before = loader.load_calls();
    let over = manager
        .acquire_composite(&["atd", "unrelated"], AcquireOptions::default())
        .await;
    assert!(matches!(
        over,
        Err(RuntimeError::MemoryBudgetExceeded { .. })
    ));
    assert_eq!(loader.load_calls(), loads_before);
    drop(leases);
    Ok(())
}

#[tokio::test]
async fn test_manager_multi_capability_registration_preload_and_event_stream() -> anyhow::Result<()>
{
    let all_caps = [
        (ModelCapability::Chat, "chat"),
        (ModelCapability::Tts, "tts"),
        (ModelCapability::Asr, "asr"),
        (ModelCapability::Music, "music"),
        (ModelCapability::Video, "video"),
        (ModelCapability::Image, "image"),
        (ModelCapability::Svg, "svg"),
        (ModelCapability::TurnDetection, "turn-detection"),
        (ModelCapability::Realtime, "realtime"),
        (ModelCapability::Decide, "decide"),
    ];
    for (cap, slug) in all_caps {
        assert_eq!(cap.as_str(), slug);
    }

    let driver = Arc::new(TestMemoryDriver::new(64_000));
    let loader = Arc::new(ConfigurableLoader::new(driver.allocated_handle()));
    let manager = ModelManager::new(
        driver,
        RuntimeConfig {
            memory_budget_bytes: Some(50_000),
            ..RuntimeConfig::default()
        },
    );
    manager.register_model(
        descriptor(
            "omni",
            2_000,
            vec![
                ModelCapability::Chat,
                ModelCapability::Decide,
                ModelCapability::Realtime,
            ],
        ),
        loader,
    );

    let mut rx = manager.subscribe_events();
    let snap = manager.preload("omni", AcquireOptions::default()).await?;
    assert_eq!(snap.state, ModelState::Ready);
    assert_eq!(snap.active_leases, 0);
    assert_eq!(snap.load_count, 1);

    assert!(manager.unload("omni").await?);

    let e1 = rx.recv().await?;
    let e2 = rx.recv().await?;
    let e3 = rx.recv().await?;
    assert!(
        matches!(e1, RuntimeEvent::ModelLoading { ref model_id, first_load: true, .. } if model_id == "omni")
    );
    assert!(
        matches!(e2, RuntimeEvent::ModelLoaded { ref model_id, allocated_bytes: 2_000, first_load: true, .. } if model_id == "omni")
    );
    assert!(
        matches!(e3, RuntimeEvent::ModelUnloaded { ref model_id, ref reason, device_allocated_bytes: 0 } if model_id == "omni" && reason == "manual")
    );
    Ok(())
}

// ===========================================================================
// Group B: JobManager Lifecycle, Transitions, Cancellation, Metadata (9)
// ===========================================================================

#[test]
fn test_jobs_create_and_full_success_lifecycle() -> anyhow::Result<()> {
    let mgr = JobManager::new();
    let (created, token) = mgr.create(ModelCapability::Video, "wan-2.2-fp8");
    assert_eq!(created.state, JobState::Queued);
    assert!(!created.state.is_terminal());
    assert!((created.progress - 0.0).abs() < 1e-6);
    assert_eq!(created.stage, "queued");
    assert!(!token.is_cancelled());

    // Progress must clamp out-of-range values into 0.0..=1.0.
    let loading =
        mgr.update_progress(&created.id, JobState::LoadingModel, -0.5, "loading weights")?;
    assert_eq!(loading.state, JobState::LoadingModel);
    assert!((loading.progress - 0.0).abs() < 1e-6);

    let running = mgr.update_progress(&created.id, JobState::Running, 1.8, "denoising 8/8")?;
    assert_eq!(running.state, JobState::Running);
    assert!((running.progress - 1.0).abs() < 1e-6);

    let done = mgr.complete(&created.id, Some("art-video-42".to_owned()))?;
    assert_eq!(done.state, JobState::Completed);
    assert!(done.state.is_terminal());
    assert_eq!(done.artifact_id.as_deref(), Some("art-video-42"));
    assert!((done.progress - 1.0).abs() < 1e-6);
    assert_eq!(done.stage, "completed");

    let fetched = mgr.get(&created.id)?;
    assert_eq!(fetched.state, JobState::Completed);
    assert_eq!(fetched.artifact_id.as_deref(), Some("art-video-42"));
    Ok(())
}

#[test]
fn test_jobs_failure_lifecycle_and_terminal_immutability() -> anyhow::Result<()> {
    let mgr = JobManager::new();
    let (job, _tok) = mgr.create(ModelCapability::Music, "ace-music-v1-flash");
    mgr.update_progress(&job.id, JobState::Running, 0.35, "sampling")?;

    let failed = mgr.fail(&job.id, "out of GPU memory")?;
    assert_eq!(failed.state, JobState::Failed);
    assert!(failed.state.is_terminal());
    assert_eq!(failed.error.as_deref(), Some("out of GPU memory"));
    assert_eq!(failed.stage, "failed");

    // All subsequent mutations must be ignored once terminal.
    let after_prog = mgr.update_progress(&job.id, JobState::Running, 0.9, "resumed")?;
    assert_eq!(after_prog.state, JobState::Failed);
    assert!((after_prog.progress - 0.35).abs() < 1e-6);

    let after_meta = mgr.patch_metadata(&job.id, serde_json::json!({"ignored": true}))?;
    assert!(after_meta.metadata.is_none());

    let after_done = mgr.complete(&job.id, Some("ghost-art".to_owned()))?;
    assert_eq!(after_done.state, JobState::Failed);
    assert!(after_done.artifact_id.is_none());
    Ok(())
}

#[test]
fn test_jobs_cancel_from_queued_and_running_sets_cooperative_token() -> anyhow::Result<()> {
    let mgr = JobManager::new();
    let (q_job, q_tok) = mgr.create(ModelCapability::Svg, "unlimited-svg");
    let (r_job, r_tok) = mgr.create(ModelCapability::Asr, "cohere-transcribe-nano");

    let q_atomic = q_tok.as_atomic();
    let r_atomic = r_tok.as_atomic();
    assert!(!q_atomic.load(Ordering::Relaxed));

    // Cancel directly from Queued.
    let q_res = mgr.cancel(&q_job.id)?;
    assert_eq!(q_res.state, JobState::Cancelled);
    assert!(q_tok.is_cancelled());
    assert!(q_atomic.load(Ordering::Relaxed));

    // Advance second job to Running, then cancel.
    mgr.update_progress(&r_job.id, JobState::Running, 0.4, "decoding")?;
    let r_res = mgr.cancel(&r_job.id)?;
    assert_eq!(r_res.state, JobState::Cancelled);
    assert!(r_tok.is_cancelled());
    assert!(r_atomic.load(Ordering::Relaxed));

    // Subsequent fail/complete must not overwrite Cancelled state.
    assert_eq!(
        mgr.fail(&r_job.id, "late error")?.state,
        JobState::Cancelled
    );
    assert_eq!(mgr.complete(&r_job.id, None)?.state, JobState::Cancelled);
    Ok(())
}

#[test]
fn test_jobs_unknown_id_errors_across_all_operations() {
    let mgr = JobManager::new();
    let missing = "00000000-0000-0000-0000-000000000000";

    assert!(matches!(
        mgr.get(missing),
        Err(RuntimeError::JobNotFound(_))
    ));
    assert!(matches!(
        mgr.update_progress(missing, JobState::Running, 0.1, "x"),
        Err(RuntimeError::JobNotFound(_))
    ));
    assert!(matches!(
        mgr.update_progress_with_meta(missing, JobState::Running, 0.1, "x", None),
        Err(RuntimeError::JobNotFound(_))
    ));
    assert!(matches!(
        mgr.patch_metadata(missing, serde_json::json!({"a": 1})),
        Err(RuntimeError::JobNotFound(_))
    ));
    assert!(matches!(
        mgr.complete(missing, None),
        Err(RuntimeError::JobNotFound(_))
    ));
    assert!(matches!(
        mgr.complete_with_meta(missing, None, None),
        Err(RuntimeError::JobNotFound(_))
    ));
    assert!(matches!(
        mgr.fail(missing, "boom"),
        Err(RuntimeError::JobNotFound(_))
    ));
    assert!(matches!(
        mgr.cancel(missing),
        Err(RuntimeError::JobNotFound(_))
    ));
    assert!(matches!(
        mgr.subscribe(missing),
        Err(RuntimeError::JobNotFound(_))
    ));
}

#[test]
fn test_jobs_metadata_merge_preserves_existing_keys_and_overrides_updates() -> anyhow::Result<()> {
    let mgr = JobManager::new();
    let (job, _tok) = mgr.create(ModelCapability::Music, "ace-music");

    mgr.update_progress_with_meta(
        &job.id,
        JobState::Running,
        0.25,
        "step 10/40",
        Some(serde_json::json!({"bpm": 120, "step": 10})),
    )?;
    mgr.patch_metadata(&job.id, serde_json::json!({"step": 25, "vramMib": 4096}))?;
    let done = mgr.complete_with_meta(
        &job.id,
        Some("art-1".to_owned()),
        Some(serde_json::json!({"elapsedMs": 812})),
    )?;

    let meta = done.metadata.expect("metadata must be present");
    assert_eq!(meta["bpm"], 120);
    assert_eq!(meta["step"], 25);
    assert_eq!(meta["vramMib"], 4096);
    assert_eq!(meta["elapsedMs"], 812);

    // Non-object metadata replaces existing slot cleanly.
    let (job2, _tok2) = mgr.create(ModelCapability::Tts, "voxcpm2");
    mgr.patch_metadata(&job2.id, serde_json::json!({"k": "v"}))?;
    let replaced = mgr.patch_metadata(&job2.id, serde_json::json!(["a", "b"]))?;
    assert_eq!(replaced.metadata, Some(serde_json::json!(["a", "b"])));
    Ok(())
}

#[tokio::test]
async fn test_jobs_sse_broadcast_subscription_delivers_ordered_events() -> anyhow::Result<()> {
    let mgr = JobManager::new();
    let (job, _tok) = mgr.create(ModelCapability::Image, "flux-schnell");

    let (snap_a, mut rx_a) = mgr.subscribe(&job.id)?;
    let (snap_b, mut rx_b) = mgr.subscribe(&job.id)?;
    assert_eq!(snap_a.state, JobState::Queued);
    assert_eq!(snap_b.id, job.id);

    mgr.update_progress(&job.id, JobState::LoadingModel, 0.1, "loading")?;
    mgr.update_progress(&job.id, JobState::Running, 0.5, "step 2/4")?;
    mgr.complete(&job.id, Some("img-99".to_owned()))?;

    for rx in [&mut rx_a, &mut rx_b] {
        let e1 = rx.recv().await?;
        let e2 = rx.recv().await?;
        let e3 = rx.recv().await?;
        assert_eq!(e1.job.state, JobState::LoadingModel);
        assert_eq!(e2.job.state, JobState::Running);
        assert_eq!(e3.job.state, JobState::Completed);
        assert_eq!(e3.job.artifact_id.as_deref(), Some("img-99"));
    }
    Ok(())
}

#[test]
fn test_jobs_list_ordering_and_multi_capability_isolation() -> anyhow::Result<()> {
    let mgr = JobManager::new();
    let (j1, _) = mgr.create(ModelCapability::Video, "ltx-2.5");
    let (j2, _) = mgr.create(ModelCapability::Music, "ace-music");
    let (j3, _) = mgr.create(ModelCapability::Asr, "cohere-asr");
    let (j4, _) = mgr.create(ModelCapability::Decide, "strands-decider");

    mgr.fail(&j2.id, "aborted")?;
    mgr.complete(&j3.id, Some("asr-art".to_owned()))?;

    let listed = mgr.list();
    assert_eq!(listed.len(), 4);
    assert_eq!(mgr.get(&j1.id)?.state, JobState::Queued);
    assert_eq!(mgr.get(&j2.id)?.state, JobState::Failed);
    assert_eq!(mgr.get(&j3.id)?.state, JobState::Completed);
    assert_eq!(mgr.get(&j4.id)?.state, JobState::Queued);

    // Verify deterministic sort invariant: non-increasing created_at, ascending id on ties.
    for pair in listed.windows(2) {
        assert!(
            pair[0].created_at_unix_s > pair[1].created_at_unix_s
                || (pair[0].created_at_unix_s == pair[1].created_at_unix_s
                    && pair[0].id <= pair[1].id)
        );
    }
    Ok(())
}

#[tokio::test]
async fn test_jobs_concurrent_progress_updates_and_cancellation_race() -> anyhow::Result<()> {
    let mgr = JobManager::new();
    let mut created = Vec::new();
    for i in 0..4 {
        created.push(mgr.create(ModelCapability::Video, format!("model-{i}")));
    }

    let mut handles = Vec::new();
    for (idx, (rec, tok)) in created.iter().enumerate() {
        let id = rec.id.clone();
        let m = mgr.clone();
        let cancel_flag = Arc::new(AtomicBool::new(idx % 2 == 0));
        let tok_clone = tok.clone();
        handles.push(tokio::spawn(async move {
            for step in 1..=20 {
                if tok_clone.is_cancelled() {
                    break;
                }
                let _ = m.update_progress_with_meta(
                    &id,
                    JobState::Running,
                    step as f32 / 20.0,
                    format!("step {step}/20"),
                    Some(serde_json::json!({"step": step})),
                );
                if cancel_flag.load(Ordering::Relaxed) && step == 5 {
                    let _ = m.cancel(&id);
                }
                tokio::task::yield_now().await;
            }
            let _ = m.complete(&id, Some(format!("art-{idx}")));
        }));
    }

    for h in handles {
        h.await?;
    }

    for (idx, (rec, tok)) in created.iter().enumerate() {
        let final_rec = mgr.get(&rec.id)?;
        if idx % 2 == 0 {
            assert_eq!(final_rec.state, JobState::Cancelled);
            assert!(tok.is_cancelled());
        } else {
            assert_eq!(final_rec.state, JobState::Completed);
            assert!(!tok.is_cancelled());
        }
    }
    Ok(())
}

#[test]
fn test_jobs_record_serde_camel_case_roundtrip() -> anyhow::Result<()> {
    let mgr = JobManager::new();
    let (job, _) = mgr.create(ModelCapability::Tts, "voxcpm2-8bit");
    let loading = mgr.update_progress_with_meta(
        &job.id,
        JobState::LoadingModel,
        0.2,
        "loading",
        Some(serde_json::json!({"voice": "default"})),
    )?;

    let json = serde_json::to_value(&loading)?;
    assert_eq!(json["state"], "loading_model");
    assert_eq!(json["modelId"], "voxcpm2-8bit");
    assert!(
        json.get("artifactId").is_none(),
        "None optionals must be omitted"
    );
    assert!(json.get("createdAtUnixS").is_some());

    let decoded: JobRecord = serde_json::from_value(json)?;
    assert_eq!(decoded.id, loading.id);
    assert_eq!(decoded.state, JobState::LoadingModel);
    assert_eq!(decoded.model_id, "voxcpm2-8bit");
    assert_eq!(decoded.metadata, loading.metadata);
    Ok(())
}

// ===========================================================================
// Group C: ArtifactStore Persistence, Security, Isolation, Migration (9)
// ===========================================================================

#[tokio::test]
async fn test_artifacts_put_get_roundtrip_and_mime_metadata_preservation() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = ArtifactStore::open(tmp.path())?;
    assert_eq!(store.root_dir(), tmp.path());

    let payload = b"RIFF\x24\x00\x00\x00WAVEfmt mock-wav-bytes";
    let long_title = "a".repeat(310);
    let extra_meta = serde_json::json!({"sampleRate": 48_000, "channels": 2, "seed": 7});

    let meta = store
        .put_bytes_with_metadata(
            ModelCapability::Tts,
            "voxcpm2-8bit",
            "audio/wav",
            ".WAV",
            &long_title,
            payload,
            Some(extra_meta.clone()),
        )
        .await?;

    assert!(Uuid::parse_str(&meta.id).is_ok());
    assert_eq!(
        meta.extension, "wav",
        "leading dot and uppercase must be normalized"
    );
    assert_eq!(meta.size_bytes, payload.len() as u64);
    assert_eq!(meta.mime_type, "audio/wav");
    assert_eq!(
        meta.title.chars().count(),
        240,
        "title must be capped at 240 chars"
    );
    assert_eq!(meta.metadata, Some(extra_meta.clone()));

    let (sync_meta, sync_path) = store.get(&meta.id)?;
    let (async_meta, async_path) = store.get_async(&meta.id).await?;
    assert_eq!(sync_path, async_path);
    assert_eq!(sync_meta.id, async_meta.id);
    assert_eq!(async_meta.mime_type, "audio/wav");
    assert_eq!(async_meta.metadata, Some(extra_meta));
    assert_eq!(tokio::fs::read(&async_path).await?, payload);
    Ok(())
}

#[tokio::test]
async fn test_artifacts_path_traversal_absolute_and_nul_id_rejection() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = ArtifactStore::open(tmp.path())?;

    let hostile_ids = [
        "../etc/passwd",
        "../../tensa.sqlite3",
        "/etc/passwd",
        "artifacts/foo",
        "00000000-0000-0000-0000-000000000000\0.wav",
        "",
        "   ",
        "not-a-uuid",
        // Valid UUID format but never stored.
        "11111111-2222-3333-4444-555555555555",
    ];

    for bad_id in hostile_ids {
        assert!(
            matches!(store.get(bad_id), Err(RuntimeError::ArtifactNotFound(_))),
            "sync get must reject `{bad_id:?}`"
        );
        assert!(
            matches!(
                store.get_async(bad_id).await,
                Err(RuntimeError::ArtifactNotFound(_))
            ),
            "async get must reject `{bad_id:?}`"
        );
        assert!(
            matches!(
                store.delete(bad_id).await,
                Err(RuntimeError::ArtifactNotFound(_))
            ),
            "delete must reject `{bad_id:?}`"
        );
    }
    Ok(())
}

#[tokio::test]
async fn test_artifacts_invalid_extension_injection_rejection() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = ArtifactStore::open(tmp.path())?;

    let bad_exts = [
        "",
        "...",
        "../sh",
        "wav/../../pwn",
        "a\0b",
        "mp 4",
        "svg;rm",
        "aaaaaaaaaaaaaaaaa", // 17 chars (> 16 max)
        "tar.gz",            // inner dot not alphanumeric
    ];

    for ext in bad_exts {
        let res = store
            .put_bytes(
                ModelCapability::Svg,
                "unlimited-svg",
                "image/svg+xml",
                ext,
                "bad ext test",
                b"data",
            )
            .await;
        assert!(
            matches!(res, Err(RuntimeError::InvalidArgument(_))),
            "extension `{ext:?}` must be rejected with InvalidArgument, got {res:?}"
        );
    }

    // Confirm zero blobs or DB rows were written.
    assert!(store.list_history(None, 100)?.is_empty());
    let mut rd = tokio::fs::read_dir(tmp.path().join("artifacts")).await?;
    assert!(rd.next_entry().await?.is_none());
    Ok(())
}

#[tokio::test]
async fn test_artifacts_history_filtering_ordering_limit_clamping_and_urls() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = ArtifactStore::open(tmp.path())?;

    let a_tts = store
        .put_bytes(
            ModelCapability::Tts,
            "vox",
            "audio/wav",
            "wav",
            "tts clip",
            b"1",
        )
        .await?;
    let a_asr = store
        .put_bytes(
            ModelCapability::Asr,
            "asr",
            "application/json",
            "json",
            "asr out",
            b"2",
        )
        .await?;
    let a_svg1 = store
        .put_bytes(
            ModelCapability::Svg,
            "svg",
            "image/svg+xml",
            "svg",
            "svg 1",
            b"3",
        )
        .await?;
    let a_svg2 = store
        .put_bytes(
            ModelCapability::Svg,
            "svg",
            "image/svg+xml",
            "svg",
            "svg 2",
            b"4",
        )
        .await?;
    let a_vid = store
        .put_bytes(
            ModelCapability::Video,
            "ltx",
            "video/mp4",
            "mp4",
            "vid",
            b"5",
        )
        .await?;
    let a_img = store
        .put_bytes(
            ModelCapability::Image,
            "flux",
            "image/png",
            "png",
            "img",
            b"6",
        )
        .await?;
    let a_atd = store
        .put_bytes(
            ModelCapability::TurnDetection,
            "atd",
            "application/json",
            "json",
            "atd",
            b"7",
        )
        .await?;
    let a_rt = store
        .put_bytes(
            ModelCapability::Realtime,
            "rt",
            "audio/wav",
            "wav",
            "rt",
            b"8",
        )
        .await?;
    let a_dec = store
        .put_bytes(
            ModelCapability::Decide,
            "decide",
            "application/json",
            "json",
            "dec",
            b"9",
        )
        .await?;

    let all = store.list_history_async(None, 100).await?;
    assert_eq!(all.len(), 9);
    assert!(
        all.iter()
            .any(|h| h.artifact.id == a_tts.id && h.url == format!("/v1/artifacts/{}", a_tts.id))
    );
    assert!(
        all.iter()
            .any(|h| h.artifact.id == a_asr.id && h.artifact.capability == ModelCapability::Asr)
    );
    assert!(
        all.iter()
            .any(|h| h.artifact.id == a_vid.id && h.artifact.capability == ModelCapability::Video)
    );
    assert!(
        all.iter()
            .any(|h| h.artifact.id == a_img.id && h.artifact.capability == ModelCapability::Image)
    );
    assert!(all.iter().any(|h| {
        h.artifact.id == a_atd.id && h.artifact.capability == ModelCapability::TurnDetection
    }));
    assert!(all.iter().any(|h| {
        h.artifact.id == a_rt.id && h.artifact.capability == ModelCapability::Realtime
    }));
    assert!(
        all.iter()
            .any(|h| h.artifact.id == a_dec.id && h.artifact.capability == ModelCapability::Decide)
    );

    let svgs = store.list_history(Some(ModelCapability::Svg), 10)?;
    assert_eq!(svgs.len(), 2);
    assert!(
        svgs.iter()
            .all(|h| h.artifact.capability == ModelCapability::Svg)
    );
    assert!(svgs.iter().any(|h| h.artifact.id == a_svg1.id));
    assert!(svgs.iter().any(|h| h.artifact.id == a_svg2.id));

    // Limit 0 clamps to 1; huge limit clamps safely without error.
    let one = store.list_history(None, 0)?;
    assert_eq!(one.len(), 1);
    let huge = store.list_history(None, usize::MAX)?;
    assert_eq!(huge.len(), 9);
    Ok(())
}

#[tokio::test]
async fn test_artifacts_delete_removes_both_sqlite_row_and_disk_blob() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = ArtifactStore::open(tmp.path())?;

    let meta = store
        .put_bytes(
            ModelCapability::Music,
            "ace",
            "audio/wav",
            "wav",
            "song",
            b"wave-data",
        )
        .await?;
    let (_, blob_path) = store.get(&meta.id)?;
    assert!(tokio::fs::try_exists(&blob_path).await?);

    store.delete(&meta.id).await?;
    assert!(
        !tokio::fs::try_exists(&blob_path).await?,
        "disk blob must be removed symmetrically with SQLite row"
    );
    assert!(matches!(
        store.get(&meta.id),
        Err(RuntimeError::ArtifactNotFound(_))
    ));
    assert!(store.list_history(None, 10)?.is_empty());
    assert!(matches!(
        store.delete(&meta.id).await,
        Err(RuntimeError::ArtifactNotFound(_))
    ));
    Ok(())
}

#[tokio::test]
async fn test_artifacts_isolation_across_ids_and_persistence_across_reopen() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let (id1, id2) = {
        let store = ArtifactStore::open(tmp.path())?;
        let m1 = store
            .put_bytes(
                ModelCapability::Chat,
                "qwen4",
                "text/plain",
                "txt",
                "copy-1",
                b"same-payload",
            )
            .await?;
        let m2 = store
            .put_bytes(
                ModelCapability::Chat,
                "qwen4",
                "text/plain",
                "txt",
                "copy-2",
                b"same-payload",
            )
            .await?;
        assert_ne!(m1.id, m2.id);

        // Deleting m1 must leave m2 completely untouched.
        store.delete(&m1.id).await?;
        assert!(matches!(
            store.get(&m1.id),
            Err(RuntimeError::ArtifactNotFound(_))
        ));
        let (_, p2) = store.get(&m2.id)?;
        assert_eq!(tokio::fs::read(&p2).await?, b"same-payload");
        (m1.id, m2.id)
    };

    // Reopen fresh store from same directory -> m2 persists, m1 stays gone.
    let reopened = ArtifactStore::open(tmp.path())?;
    assert!(matches!(
        reopened.get(&id1),
        Err(RuntimeError::ArtifactNotFound(_))
    ));
    let (m2, p2) = reopened.get(&id2)?;
    assert_eq!(m2.title, "copy-2");
    assert_eq!(tokio::fs::read(&p2).await?, b"same-payload");
    Ok(())
}

#[tokio::test]
async fn test_artifacts_schema_auto_migration_from_legacy_db_without_metadata_col()
-> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    tokio::fs::create_dir_all(tmp.path().join("artifacts")).await?;
    let legacy_id = Uuid::new_v4().to_string();
    let db_path = tmp.path().join("tensa.sqlite3");

    // Create a pre-migration legacy schema lacking `metadata_json`.
    {
        let conn = rusqlite::Connection::open(&db_path)?;
        conn.execute_batch(
            "CREATE TABLE artifacts (
                 id TEXT PRIMARY KEY,
                 capability TEXT NOT NULL,
                 model_id TEXT NOT NULL,
                 mime_type TEXT NOT NULL,
                 extension TEXT NOT NULL,
                 size_bytes INTEGER NOT NULL,
                 title TEXT NOT NULL,
                 created_at_unix_s INTEGER NOT NULL
             );",
        )?;
        conn.execute(
            "INSERT INTO artifacts VALUES (?1, 'svg', 'legacy-svg', 'image/svg+xml', 'svg', 5, \
             'old', 1700000000)",
            rusqlite::params![legacy_id],
        )?;
    }
    tokio::fs::write(
        tmp.path()
            .join("artifacts")
            .join(format!("{legacy_id}.svg")),
        b"<svg/>",
    )
    .await?;

    // Opening ArtifactStore must silently migrate and preserve legacy rows.
    let store = ArtifactStore::open(tmp.path())?;
    let (legacy_meta, legacy_path) = store.get(&legacy_id)?;
    assert_eq!(legacy_meta.title, "old");
    assert!(legacy_meta.metadata.is_none());
    assert_eq!(tokio::fs::read(&legacy_path).await?, b"<svg/>");

    // New inserts with structured metadata must succeed on the migrated DB.
    let newer = store
        .put_bytes_with_metadata(
            ModelCapability::Svg,
            "new-svg",
            "image/svg+xml",
            "svg",
            "migrated",
            b"<svg id='2'/>",
            Some(serde_json::json!({"migrated": true})),
        )
        .await?;
    let (fetched, _) = store.get(&newer.id)?;
    assert_eq!(
        fetched.metadata,
        Some(serde_json::json!({"migrated": true}))
    );
    Ok(())
}

#[tokio::test]
async fn test_artifacts_large_payload_and_empty_payload_roundtrip() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = ArtifactStore::open(tmp.path())?;

    // Empty 0-byte payload.
    let empty = store
        .put_bytes(
            ModelCapability::Asr,
            "asr",
            "text/plain",
            "txt",
            "empty",
            b"",
        )
        .await?;
    assert_eq!(empty.size_bytes, 0);
    let (_, empty_path) = store.get_async(&empty.id).await?;
    assert!(tokio::fs::read(&empty_path).await?.is_empty());

    // Deterministic 2 MiB binary payload.
    let size = 2 * 1024 * 1024_usize;
    let large_payload: Vec<u8> = (0..size).map(|i| ((i * 31 + 17) & 0xff) as u8).collect();
    let large = store
        .put_bytes(
            ModelCapability::Video,
            "wan-2.2",
            "application/octet-stream",
            "bin",
            "2mib blob",
            &large_payload,
        )
        .await?;
    assert_eq!(large.size_bytes, size as u64);
    let (_, large_path) = store.get_async(&large.id).await?;
    let read_back = tokio::fs::read(&large_path).await?;
    assert_eq!(read_back.len(), large_payload.len());
    assert_eq!(read_back, large_payload);
    Ok(())
}

#[tokio::test]
async fn test_artifacts_concurrent_put_list_delete_under_wal() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = ArtifactStore::open(tmp.path())?;

    let mut handles = Vec::with_capacity(10);
    for worker in 0..10_u8 {
        let s = store.clone();
        handles.push(tokio::spawn(async move {
            let mut ids = Vec::with_capacity(3);
            for j in 0..3_u8 {
                let data = vec![worker.wrapping_add(j); 256];
                let meta = s
                    .put_bytes(
                        ModelCapability::Tts,
                        "voxcpm2",
                        "audio/wav",
                        "wav",
                        &format!("w{worker}-j{j}"),
                        &data,
                    )
                    .await?;
                let (fetched, path) = s.get_async(&meta.id).await?;
                assert_eq!(fetched.size_bytes, 256);
                assert_eq!(tokio::fs::read(&path).await?, data);
                let _ = s.list_history_async(Some(ModelCapability::Tts), 20).await?;
                ids.push(meta.id);
            }
            for id in ids {
                s.delete(&id).await?;
            }
            anyhow::Ok(())
        }));
    }

    for h in handles {
        h.await??;
    }

    assert!(store.list_history(None, 100)?.is_empty());
    let mut rd = tokio::fs::read_dir(tmp.path().join("artifacts")).await?;
    assert!(
        rd.next_entry().await?.is_none(),
        "zero orphan blob files may remain after concurrent cleanup"
    );
    Ok(())
}
