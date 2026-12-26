//! Domain D28 Concurrency, Mixed-Priority Eviction & Embed Capability E2E Suite for `tensa-runtime`
//! (`clade:VP-50`).
//!
//! Strictly deterministic, zero-network, `#![forbid(unsafe_code)]` tests covering:
//! - `ModelCapability::Embed` (`"embed"`) full roundtrip across `ModelManager`, `ArtifactStore`
//!   (SQLite persistence, capability filtering, reopen, symmetric delete), and `JobManager`
//! - Mixed-priority LRU eviction combining pinned, actively leased, expired-TTL, infinite-TTL, and
//!   cold unpinned models, plus `try_acquire_if_ready` LRU refresh & unpin-via-unload
//! - High-concurrency 24-task acquire / unload / pin / evict race stress, 24-task singleflight
//!   cold-load storm, `keep_alive = 0` churn, and concurrent watchdog sweeps asserting strict
//!   `allocated_bytes == 0` reclamation
//! - `ModelLease` drop-on-panic cleanup (both standard and `keep_alive = 0` auto-reclaim)
//! - `ArtifactStore` reopen after `PRAGMA wal_checkpoint(TRUNCATE)`, concurrent delete-while-list &
//!   get races, multibyte Unicode title truncation & extension sanitization, and `JobManager`
//!   broadcast lag & multi-subscriber terminal immutability.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::{
    any::Any,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use tensa_core::{DeviceKind, MetalTier};
use tensa_runtime::{
    AcquireOptions, ArtifactStore, JobManager, JobState, LoadedModel, MemoryDriver,
    ModelCapability, ModelDescriptor, ModelLoader, ModelManager, ModelState, RuntimeConfig,
    RuntimeError, RuntimeEvent,
};

// ===========================================================================
// Deterministic Test Doubles
// ===========================================================================

#[derive(Debug)]
struct CountingDriver {
    recommended_max_bytes: u64,
    allocated_bytes: Arc<AtomicU64>,
    reclaim_calls: Arc<AtomicUsize>,
}

impl CountingDriver {
    fn new(recommended_max_bytes: u64) -> Self {
        Self {
            recommended_max_bytes,
            allocated_bytes: Arc::new(AtomicU64::new(0)),
            reclaim_calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl MemoryDriver for CountingDriver {
    fn device_name(&self) -> String {
        "D28 Deterministic Test Device".to_owned()
    }

    fn device_kind(&self) -> DeviceKind {
        DeviceKind::Cpu
    }

    fn metal_tier(&self) -> Option<MetalTier> {
        None
    }

    fn current_allocated_bytes(&self) -> u64 {
        self.allocated_bytes.load(Ordering::SeqCst)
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
struct MockEmbedEngine {
    id: String,
    dim: usize,
    bytes: u64,
    caps: Vec<ModelCapability>,
    allocated: Arc<AtomicU64>,
}

impl Drop for MockEmbedEngine {
    fn drop(&mut self) {
        self.allocated.fetch_sub(self.bytes, Ordering::SeqCst);
    }
}

impl LoadedModel for MockEmbedEngine {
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
struct CountingLoader {
    allocated: Arc<AtomicU64>,
    load_calls: Arc<AtomicUsize>,
    delay: Duration,
    dim: usize,
}

impl CountingLoader {
    fn new(allocated: Arc<AtomicU64>, delay: Duration) -> Self {
        Self {
            allocated,
            load_calls: Arc::new(AtomicUsize::new(0)),
            delay,
            dim: 1024,
        }
    }
}

impl ModelLoader for CountingLoader {
    fn load(&self, desc: &ModelDescriptor) -> tensa_runtime::Result<Box<dyn LoadedModel>> {
        self.load_calls.fetch_add(1, Ordering::SeqCst);
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        self.allocated
            .fetch_add(desc.estimated_bytes, Ordering::SeqCst);
        Ok(Box::new(MockEmbedEngine {
            id: desc.id.clone(),
            dim: self.dim,
            bytes: desc.estimated_bytes,
            caps: desc.capabilities.clone(),
            allocated: Arc::clone(&self.allocated),
        }))
    }
}

fn make_desc(
    id: &str,
    cap: ModelCapability,
    bytes: u64,
    default_keep_alive_s: Option<u64>,
) -> ModelDescriptor {
    ModelDescriptor {
        id: id.to_owned(),
        family: format!("{}-family", cap.as_str()),
        capabilities: vec![cap],
        estimated_bytes: bytes,
        source_path: None,
        default_keep_alive_s,
    }
}

async fn wait_until_fully_unloaded(
    mgr: &ModelManager,
    allocated: &AtomicU64,
    timeout: Duration,
) -> bool {
    let deadline = tokio::time::Instant::now() + timeout;
    while tokio::time::Instant::now() < deadline {
        if allocated.load(Ordering::SeqCst) == 0
            && mgr
                .list_models()
                .iter()
                .all(|s| s.state == ModelState::Unloaded)
        {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    allocated.load(Ordering::SeqCst) == 0
        && mgr
            .list_models()
            .iter()
            .all(|s| s.state == ModelState::Unloaded)
}

// ===========================================================================
// 1. ModelCapability::Embed Full Roundtrip (Tests 1-5)
// ===========================================================================

#[tokio::test]
async fn r01_embed_capability_slug_serde_and_manager_lifecycle() -> anyhow::Result<()> {
    assert_eq!(ModelCapability::Embed.as_str(), "embed");
    let json = serde_json::to_string(&ModelCapability::Embed)?;
    assert_eq!(json, "\"embed\"");
    let parsed: ModelCapability = serde_json::from_str(&json)?;
    assert_eq!(parsed, ModelCapability::Embed);

    let driver = Arc::new(CountingDriver::new(64_000));
    let loader = Arc::new(CountingLoader::new(
        Arc::clone(&driver.allocated_bytes),
        Duration::ZERO,
    ));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(16_000),
            ..RuntimeConfig::default()
        },
    );
    mgr.register_model(
        make_desc("bge-m3-embed", ModelCapability::Embed, 4_000, None),
        loader,
    );

    let lease = mgr
        .acquire("bge-m3-embed", AcquireOptions::default())
        .await?;
    assert_eq!(lease.capabilities(), &[ModelCapability::Embed]);
    let eng = lease
        .downcast_ref::<MockEmbedEngine>()
        .expect("downcast embed engine");
    assert_eq!(eng.id, "bge-m3-embed");
    assert_eq!(eng.dim, 1024);

    let snap = mgr.list_models().into_iter().next().unwrap();
    assert_eq!(snap.descriptor.capabilities, vec![ModelCapability::Embed]);
    assert_eq!(snap.state, ModelState::Ready);
    assert_eq!(snap.allocated_bytes, 4_000);
    assert_eq!(snap.active_leases, 1);

    drop(lease);
    assert!(mgr.unload("bge-m3-embed").await?);
    assert_eq!(driver.current_allocated_bytes(), 0);
    assert_eq!(mgr.status().tracked_model_bytes, 0);
    Ok(())
}

#[tokio::test]
async fn r02_embed_artifact_store_sqlite_persistence_filter_and_delete_symmetry()
-> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let embed_id = {
        let store = ArtifactStore::open(tmp.path())?;
        let meta = store
            .put_bytes_with_metadata(
                ModelCapability::Embed,
                "bge-m3-embed",
                "application/octet-stream",
                "f32vec",
                "dense embedding batch",
                &[0_u8; 64],
                Some(serde_json::json!({ "dim": 16, "normalized": true })),
            )
            .await?;
        let _chat = store
            .put_bytes(
                ModelCapability::Chat,
                "qwen3",
                "text/plain",
                "txt",
                "chat out",
                b"hi",
            )
            .await?;

        let embed_only = store
            .list_history_async(Some(ModelCapability::Embed), 10)
            .await?;
        assert_eq!(embed_only.len(), 1);
        assert_eq!(embed_only[0].artifact.id, meta.id);
        assert_eq!(embed_only[0].artifact.capability, ModelCapability::Embed);
        assert_eq!(
            embed_only[0].artifact.metadata,
            Some(serde_json::json!({ "dim": 16, "normalized": true }))
        );
        meta.id
    };

    // Reopen SQLite store to verify `row_to_meta` decodes `"embed"` back to ModelCapability::Embed
    let reopened = ArtifactStore::open(tmp.path())?;
    let (fetched, blob_path) = reopened.get_async(&embed_id).await?;
    assert_eq!(fetched.capability, ModelCapability::Embed);
    assert_eq!(fetched.size_bytes, 64);
    assert!(tokio::fs::try_exists(&blob_path).await?);

    // Delete symmetry: both SQLite row and blob file must vanish
    reopened.delete(&embed_id).await?;
    assert!(!tokio::fs::try_exists(&blob_path).await?);
    assert!(
        reopened
            .list_history(Some(ModelCapability::Embed), 10)?
            .is_empty()
    );
    assert_eq!(
        reopened
            .list_history(Some(ModelCapability::Chat), 10)?
            .len(),
        1
    );
    Ok(())
}

#[tokio::test]
async fn r03_embed_job_manager_full_lifecycle_metadata_and_sse() -> anyhow::Result<()> {
    let jobs = JobManager::new();
    let (rec, token) = jobs.create(ModelCapability::Embed, "bge-m3-embed");
    assert_eq!(rec.capability, ModelCapability::Embed);
    assert!(!token.is_cancelled());

    let (_, mut rx) = jobs.subscribe(&rec.id)?;
    jobs.update_progress(&rec.id, JobState::LoadingModel, 0.1, "loading embed")?;
    jobs.update_progress_with_meta(
        &rec.id,
        JobState::Running,
        0.5,
        "encoding 128 chunks",
        Some(serde_json::json!({ "chunks": 128 })),
    )?;
    let done = jobs.complete_with_meta(
        &rec.id,
        Some("art-embed-1".to_owned()),
        Some(serde_json::json!({ "dim": 1024 })),
    )?;

    assert_eq!(done.state, JobState::Completed);
    assert_eq!(done.capability, ModelCapability::Embed);
    assert_eq!(done.artifact_id.as_deref(), Some("art-embed-1"));
    assert_eq!(
        done.metadata,
        Some(serde_json::json!({ "chunks": 128, "dim": 1024 }))
    );

    let wire = serde_json::to_string(&done)?;
    assert!(wire.contains("\"capability\":\"embed\""));

    let e1 = rx.recv().await?;
    let e2 = rx.recv().await?;
    let e3 = rx.recv().await?;
    assert_eq!(e1.job.state, JobState::LoadingModel);
    assert_eq!(e2.job.state, JobState::Running);
    assert_eq!(e3.job.state, JobState::Completed);
    Ok(())
}

#[tokio::test]
async fn r04_embed_composite_acquire_co_residency_with_chat() -> anyhow::Result<()> {
    let driver = Arc::new(CountingDriver::new(64_000));
    let loader = Arc::new(CountingLoader::new(
        Arc::clone(&driver.allocated_bytes),
        Duration::ZERO,
    ));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(10_000),
            ..RuntimeConfig::default()
        },
    );
    mgr.register_model(
        make_desc("embed-bge", ModelCapability::Embed, 3_000, None),
        loader.clone(),
    );
    mgr.register_model(
        make_desc("chat-qwen", ModelCapability::Chat, 6_000, None),
        loader,
    );

    let leases = mgr
        .acquire_composite(&["embed-bge", "chat-qwen"], AcquireOptions::default())
        .await?;
    assert_eq!(leases.len(), 2);
    assert_eq!(leases[0].capabilities(), &[ModelCapability::Embed]);
    assert_eq!(leases[1].capabilities(), &[ModelCapability::Chat]);
    assert_eq!(driver.current_allocated_bytes(), 9_000);

    drop(leases);
    assert_eq!(mgr.unload_all_idle().await, 2);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn r05_embed_try_acquire_if_ready_cold_vs_warm_and_after_unload() -> anyhow::Result<()> {
    let driver = Arc::new(CountingDriver::new(64_000));
    let loader = Arc::new(CountingLoader::new(
        Arc::clone(&driver.allocated_bytes),
        Duration::ZERO,
    ));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(10_000),
            ..RuntimeConfig::default()
        },
    );
    mgr.register_model(
        make_desc("embed-small", ModelCapability::Embed, 2_000, None),
        loader.clone(),
    );

    // Cold model returns None without triggering load
    assert!(mgr.try_acquire_if_ready("embed-small").is_none());
    assert_eq!(loader.load_calls.load(Ordering::SeqCst), 0);

    // Warm model returns Some(lease) and blocks unload while held
    let _ = mgr
        .preload("embed-small", AcquireOptions::default())
        .await?;
    let lease = mgr
        .try_acquire_if_ready("embed-small")
        .expect("ready model should yield lease");
    assert!(matches!(
        mgr.unload("embed-small").await,
        Err(RuntimeError::ModelBusy {
            active_leases: 1,
            ..
        })
    ));
    drop(lease);

    assert!(mgr.unload("embed-small").await?);
    assert!(mgr.try_acquire_if_ready("embed-small").is_none());
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

// ===========================================================================
// 2. Mixed-Priority LRU Eviction (Tests 6-10)
// ===========================================================================

#[tokio::test]
async fn r06_mixed_priority_lru_evicts_coldest_unpinned_preserving_pinned_and_leased()
-> anyhow::Result<()> {
    let driver = Arc::new(CountingDriver::new(64_000));
    let loader = Arc::new(CountingLoader::new(
        Arc::clone(&driver.allocated_bytes),
        Duration::ZERO,
    ));
    // Budget fits 5 * 2_000 = 10_000; adding a 4_000 model requires evicting exactly 2 models.
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(10_000),
            ..RuntimeConfig::default()
        },
    );
    for id in ["pinned", "leased", "old_cold", "mid_cold", "fresh_cold"] {
        mgr.register_model(
            make_desc(id, ModelCapability::Chat, 2_000, None),
            loader.clone(),
        );
    }
    mgr.register_model(
        make_desc("new_big", ModelCapability::Embed, 4_000, None),
        loader,
    );

    // 1. Pinned (oldest timestamp, but pinned!)
    let lp = mgr
        .acquire(
            "pinned",
            AcquireOptions {
                keep_alive: None,
                pin: true,
            },
        )
        .await?;
    drop(lp);
    tokio::time::sleep(Duration::from_millis(12)).await;

    // 2. Actively leased (second oldest, but active lease!)
    let lease_active = mgr.acquire("leased", AcquireOptions::default()).await?;
    tokio::time::sleep(Duration::from_millis(12)).await;

    // 3-5. Three idle unpinned models in strict age order
    for id in ["old_cold", "mid_cold", "fresh_cold"] {
        let l = mgr.acquire(id, AcquireOptions::default()).await?;
        drop(l);
        tokio::time::sleep(Duration::from_millis(12)).await;
    }

    let mut rx = mgr.subscribe_events();
    let lease_new = mgr.acquire("new_big", AcquireOptions::default()).await?;

    // Collect eviction events
    let mut evicted = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        if let RuntimeEvent::ModelUnloaded {
            model_id, reason, ..
        } = ev
            && reason == "lru_eviction"
        {
            evicted.push(model_id);
        }
    }
    assert_eq!(evicted, vec!["old_cold".to_owned(), "mid_cold".to_owned()]);

    let states: std::collections::HashMap<String, ModelState> = mgr
        .list_models()
        .into_iter()
        .map(|s| (s.descriptor.id, s.state))
        .collect();
    assert_eq!(states["pinned"], ModelState::Ready);
    assert_eq!(states["leased"], ModelState::Ready);
    assert_eq!(states["fresh_cold"], ModelState::Ready);
    assert_eq!(states["new_big"], ModelState::Ready);
    assert_eq!(states["old_cold"], ModelState::Unloaded);
    assert_eq!(states["mid_cold"], ModelState::Unloaded);
    assert_eq!(driver.current_allocated_bytes(), 10_000);

    drop(lease_new);
    drop(lease_active);
    let _ = mgr.unload_all_idle().await;
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn r07_mixed_priority_touch_refreshes_lru_order_via_try_acquire_if_ready()
-> anyhow::Result<()> {
    let driver = Arc::new(CountingDriver::new(64_000));
    let loader = Arc::new(CountingLoader::new(
        Arc::clone(&driver.allocated_bytes),
        Duration::ZERO,
    ));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(6_000),
            ..RuntimeConfig::default()
        },
    );
    for id in ["a", "b", "c", "d"] {
        mgr.register_model(
            make_desc(id, ModelCapability::Embed, 2_000, None),
            loader.clone(),
        );
    }

    // Load a -> b -> c
    for id in ["a", "b", "c"] {
        let l = mgr.acquire(id, AcquireOptions::default()).await?;
        drop(l);
        tokio::time::sleep(Duration::from_millis(12)).await;
    }

    // Touch `a` via try_acquire_if_ready so `b` becomes the LRU victim
    let touch = mgr.try_acquire_if_ready("a").expect("a is ready");
    drop(touch);
    tokio::time::sleep(Duration::from_millis(12)).await;

    let lease_d = mgr.acquire("d", AcquireOptions::default()).await?;
    let states: std::collections::HashMap<String, ModelState> = mgr
        .list_models()
        .into_iter()
        .map(|s| (s.descriptor.id, s.state))
        .collect();
    assert_eq!(states["a"], ModelState::Ready);
    assert_eq!(states["b"], ModelState::Unloaded);
    assert_eq!(states["c"], ModelState::Ready);
    assert_eq!(states["d"], ModelState::Ready);

    drop(lease_d);
    let _ = mgr.unload_all_idle().await;
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn r08_mixed_priority_ttl_sweep_with_pinned_leased_infinite_and_expired() -> anyhow::Result<()>
{
    let driver = Arc::new(CountingDriver::new(64_000));
    let loader = Arc::new(CountingLoader::new(
        Arc::clone(&driver.allocated_bytes),
        Duration::ZERO,
    ));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(16_000),
            default_keep_alive: Duration::from_millis(25),
            watchdog_interval: Duration::from_secs(60),
        },
    );
    mgr.register_model(
        make_desc("pinned", ModelCapability::Chat, 2_000, None),
        loader.clone(),
    );
    mgr.register_model(
        make_desc("leased", ModelCapability::Chat, 2_000, None),
        loader.clone(),
    );
    mgr.register_model(
        make_desc("forever", ModelCapability::Embed, 2_000, Some(u64::MAX)),
        loader.clone(),
    );
    mgr.register_model(
        make_desc("expired", ModelCapability::Embed, 2_000, None),
        loader,
    );

    let l_pin = mgr
        .acquire(
            "pinned",
            AcquireOptions {
                keep_alive: Some(Duration::from_millis(10)),
                pin: true,
            },
        )
        .await?;
    drop(l_pin);
    let l_busy = mgr.acquire("leased", AcquireOptions::default()).await?;
    let l_for = mgr.acquire("forever", AcquireOptions::default()).await?;
    drop(l_for);
    let l_exp = mgr.acquire("expired", AcquireOptions::default()).await?;
    drop(l_exp);

    tokio::time::sleep(Duration::from_millis(45)).await;
    let mut rx = mgr.subscribe_events();
    let swept = mgr.sweep_expired().await;
    assert_eq!(swept, 1);
    assert_eq!(driver.current_allocated_bytes(), 6_000);

    let ev = rx.try_recv()?;
    assert!(matches!(
        ev,
        RuntimeEvent::ModelUnloaded {
            ref model_id,
            ref reason,
            ..
        } if model_id == "expired" && reason == "ttl"
    ));

    drop(l_busy);
    let _ = mgr.unload_all_idle().await;
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn r09_mixed_priority_budget_exceeded_preserves_unpinned_when_eviction_insufficient()
-> anyhow::Result<()> {
    let driver = Arc::new(CountingDriver::new(64_000));
    let loader = Arc::new(CountingLoader::new(
        Arc::clone(&driver.allocated_bytes),
        Duration::ZERO,
    ));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(10_000),
            ..RuntimeConfig::default()
        },
    );
    mgr.register_model(
        make_desc("pinned", ModelCapability::Chat, 4_000, None),
        loader.clone(),
    );
    mgr.register_model(
        make_desc("leased", ModelCapability::Chat, 4_000, None),
        loader.clone(),
    );
    mgr.register_model(
        make_desc("cold", ModelCapability::Embed, 2_000, None),
        loader.clone(),
    );
    // Needs 3_000 -> even evicting `cold` (2_000) only frees 2_000 (pinned+leased=8_000, 8+3=11>10)
    mgr.register_model(
        make_desc("too_big", ModelCapability::Video, 3_000, None),
        loader,
    );

    let lp = mgr
        .acquire(
            "pinned",
            AcquireOptions {
                keep_alive: None,
                pin: true,
            },
        )
        .await?;
    drop(lp);
    let ll = mgr.acquire("leased", AcquireOptions::default()).await?;
    let lc = mgr.acquire("cold", AcquireOptions::default()).await?;
    drop(lc);

    let err = mgr
        .acquire("too_big", AcquireOptions::default())
        .await
        .expect_err("must reject when evicting cold is still insufficient");
    assert!(matches!(
        err,
        RuntimeError::MemoryBudgetExceeded {
            needed_bytes: 3_000,
            used_bytes: 10_000,
            budget_bytes: 10_000,
            ..
        }
    ));
    // `cold` must NOT have been spuriously evicted!
    assert_eq!(driver.current_allocated_bytes(), 10_000);
    assert!(mgr.try_acquire_if_ready("cold").is_some());

    drop(ll);
    let _ = mgr.unload_all_idle().await;
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn r10_mixed_priority_unpin_via_explicit_unload_allows_subsequent_lru_eviction()
-> anyhow::Result<()> {
    let driver = Arc::new(CountingDriver::new(64_000));
    let loader = Arc::new(CountingLoader::new(
        Arc::clone(&driver.allocated_bytes),
        Duration::ZERO,
    ));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(4_000),
            ..RuntimeConfig::default()
        },
    );
    mgr.register_model(
        make_desc("p", ModelCapability::Chat, 3_000, None),
        loader.clone(),
    );
    mgr.register_model(make_desc("q", ModelCapability::Embed, 3_000, None), loader);

    // Pin `p` -> `q` cannot evict it
    let lp = mgr
        .acquire(
            "p",
            AcquireOptions {
                keep_alive: None,
                pin: true,
            },
        )
        .await?;
    drop(lp);
    assert!(matches!(
        mgr.acquire("q", AcquireOptions::default()).await,
        Err(RuntimeError::MemoryBudgetExceeded { .. })
    ));

    // Explicit unload clears `pinned`, so reloading `p` unpinned makes it LRU-evictable
    assert!(mgr.unload("p").await?);
    let lp2 = mgr.acquire("p", AcquireOptions::default()).await?;
    drop(lp2);
    let lq = mgr.acquire("q", AcquireOptions::default()).await?;
    assert_eq!(driver.current_allocated_bytes(), 3_000);
    assert!(mgr.try_acquire_if_ready("p").is_none());
    drop(lq);

    let _ = mgr.unload_all_idle().await;
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

// ===========================================================================
// 3. High-Concurrency 24-Task Race Stress & Zero-Leak Reclamation (Tests 11-14)
// ===========================================================================

#[tokio::test]
async fn r11_high_concurrency_24_task_acquire_unload_pin_evict_stress_zero_leak()
-> anyhow::Result<()> {
    let driver = Arc::new(CountingDriver::new(64_000));
    let loader = Arc::new(CountingLoader::new(
        Arc::clone(&driver.allocated_bytes),
        Duration::from_millis(2),
    ));
    // Tight budget: fits at most 3 of 6 models concurrently
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(6_000),
            default_keep_alive: Duration::from_millis(20),
            watchdog_interval: Duration::from_secs(60),
        },
    );
    let ids = ["m0", "m1", "m2", "m3", "m4", "m5"];
    for (i, id) in ids.iter().enumerate() {
        let cap = if i % 2 == 0 {
            ModelCapability::Embed
        } else {
            ModelCapability::Chat
        };
        mgr.register_model(make_desc(id, cap, 2_000, None), loader.clone());
    }

    let mut handles = Vec::with_capacity(24);
    for worker in 0..24_usize {
        let m = mgr.clone();
        handles.push(tokio::spawn(async move {
            for round in 0..6_usize {
                let target = ids[(worker * 5 + round * 3) % ids.len()];
                match (worker + round) % 4 {
                    0 => {
                        if let Ok(lease) = m
                            .acquire(
                                target,
                                AcquireOptions {
                                    keep_alive: Some(Duration::from_millis(15)),
                                    pin: round == 0 && worker % 6 == 0,
                                },
                            )
                            .await
                        {
                            tokio::time::sleep(Duration::from_millis(2)).await;
                            drop(lease);
                        }
                    }
                    1 => {
                        let _ = m.unload(target).await;
                    }
                    2 => {
                        if let Some(lease) = m.try_acquire_if_ready(target) {
                            tokio::task::yield_now().await;
                            drop(lease);
                        }
                    }
                    _ => {
                        let _ = m.sweep_expired().await;
                    }
                }
            }
        }));
    }

    for h in handles {
        h.await?;
    }

    let _ = mgr.unload_all_idle().await;
    assert_eq!(driver.current_allocated_bytes(), 0);
    let st = mgr.status();
    assert_eq!(st.tracked_model_bytes, 0);
    assert_eq!(st.loaded_models, 0);
    for snap in mgr.list_models() {
        assert_eq!(snap.state, ModelState::Unloaded);
        assert_eq!(snap.active_leases, 0);
        assert_eq!(snap.allocated_bytes, 0);
    }
    Ok(())
}

#[tokio::test]
async fn r12_high_concurrency_24_task_singleflight_cold_load_storm() -> anyhow::Result<()> {
    let driver = Arc::new(CountingDriver::new(64_000));
    let loader = Arc::new(CountingLoader::new(
        Arc::clone(&driver.allocated_bytes),
        Duration::from_millis(35),
    ));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(16_000),
            ..RuntimeConfig::default()
        },
    );
    mgr.register_model(
        make_desc("storm-embed", ModelCapability::Embed, 4_000, None),
        loader.clone(),
    );

    let mut handles = Vec::with_capacity(24);
    for _ in 0..24 {
        let m = mgr.clone();
        handles.push(tokio::spawn(async move {
            m.acquire("storm-embed", AcquireOptions::default()).await
        }));
    }
    let mut leases = Vec::with_capacity(24);
    for h in handles {
        leases.push(h.await??);
    }

    assert_eq!(loader.load_calls.load(Ordering::SeqCst), 1);
    assert_eq!(driver.current_allocated_bytes(), 4_000);
    assert_eq!(mgr.list_models()[0].active_leases, 24);
    assert_eq!(mgr.list_models()[0].load_count, 1);

    drop(leases);
    assert_eq!(mgr.list_models()[0].active_leases, 0);
    assert!(mgr.unload("storm-embed").await?);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn r13_high_concurrency_24_task_keep_alive_zero_churn_reclamation() -> anyhow::Result<()> {
    let driver = Arc::new(CountingDriver::new(64_000));
    let loader = Arc::new(CountingLoader::new(
        Arc::clone(&driver.allocated_bytes),
        Duration::ZERO,
    ));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(16_000),
            ..RuntimeConfig::default()
        },
    );
    for id in ["ka0", "ka1", "ka2", "ka3"] {
        mgr.register_model(
            make_desc(id, ModelCapability::Embed, 2_000, Some(0)),
            loader.clone(),
        );
    }

    let mut handles = Vec::with_capacity(24);
    for worker in 0..24_usize {
        let m = mgr.clone();
        handles.push(tokio::spawn(async move {
            let id = match worker % 4 {
                0 => "ka0",
                1 => "ka1",
                2 => "ka2",
                _ => "ka3",
            };
            for _ in 0..3 {
                let lease = m
                    .acquire(
                        id,
                        AcquireOptions {
                            keep_alive: Some(Duration::ZERO),
                            pin: false,
                        },
                    )
                    .await?;
                tokio::task::yield_now().await;
                drop(lease);
            }
            anyhow::Ok(())
        }));
    }
    for h in handles {
        h.await??;
    }

    assert!(
        wait_until_fully_unloaded(&mgr, &driver.allocated_bytes, Duration::from_secs(2)).await,
        "keep_alive=0 models must auto-reclaim to 0 bytes, still allocated={}",
        driver.current_allocated_bytes()
    );
    for snap in mgr.list_models() {
        assert_eq!(snap.state, ModelState::Unloaded);
        assert_eq!(snap.active_leases, 0);
    }
    Ok(())
}

#[tokio::test]
async fn r14_concurrent_watchdog_and_acquire_unload_no_deadlock_or_leak() -> anyhow::Result<()> {
    let driver = Arc::new(CountingDriver::new(64_000));
    let loader = Arc::new(CountingLoader::new(
        Arc::clone(&driver.allocated_bytes),
        Duration::ZERO,
    ));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(12_000),
            default_keep_alive: Duration::from_millis(20),
            watchdog_interval: Duration::from_millis(10),
        },
    );
    for id in ["w0", "w1", "w2", "w3"] {
        mgr.register_model(
            make_desc(id, ModelCapability::Embed, 2_000, None),
            loader.clone(),
        );
    }

    let wd = mgr.spawn_watchdog();
    let mut handles = Vec::with_capacity(16);
    for i in 0..16_usize {
        let m = mgr.clone();
        handles.push(tokio::spawn(async move {
            let id = ["w0", "w1", "w2", "w3"][i % 4];
            let lease = m.acquire(id, AcquireOptions::default()).await?;
            tokio::time::sleep(Duration::from_millis(5)).await;
            drop(lease);
            anyhow::Ok(())
        }));
    }
    for h in handles {
        h.await??;
    }

    // Watchdog should reclaim all idle models back to 0 bytes automatically
    assert!(
        wait_until_fully_unloaded(&mgr, &driver.allocated_bytes, Duration::from_secs(2)).await,
        "watchdog failed to reclaim to 0 bytes, remaining={}",
        driver.current_allocated_bytes()
    );
    wd.stop().await;
    assert_eq!(mgr.status().loaded_models, 0);
    Ok(())
}

// ===========================================================================
// 4. ModelLease Drop-on-Panic Cleanup (Tests 15-16)
// ===========================================================================

#[tokio::test]
async fn r15_model_lease_drop_on_task_panic_decrements_active_leases_and_allows_unload()
-> anyhow::Result<()> {
    let driver = Arc::new(CountingDriver::new(64_000));
    let loader = Arc::new(CountingLoader::new(
        Arc::clone(&driver.allocated_bytes),
        Duration::ZERO,
    ));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(16_000),
            ..RuntimeConfig::default()
        },
    );
    mgr.register_model(
        make_desc("panic-model", ModelCapability::Embed, 4_000, None),
        loader,
    );

    let m = mgr.clone();
    let join = tokio::spawn(async move {
        let _lease = m
            .acquire("panic-model", AcquireOptions::default())
            .await
            .unwrap();
        panic!("simulated worker panic while holding ModelLease");
    })
    .await;
    assert!(join.is_err() && join.unwrap_err().is_panic());

    // Lease Drop during unwind must have decremented active_leases back to 0
    let snap = mgr.list_models().into_iter().next().unwrap();
    assert_eq!(snap.active_leases, 0);
    assert_eq!(snap.state, ModelState::Ready);

    assert!(mgr.unload("panic-model").await?);
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn r16_model_lease_drop_on_panic_with_keep_alive_zero_auto_reclaims() -> anyhow::Result<()> {
    let driver = Arc::new(CountingDriver::new(64_000));
    let loader = Arc::new(CountingLoader::new(
        Arc::clone(&driver.allocated_bytes),
        Duration::ZERO,
    ));
    let mgr = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(16_000),
            ..RuntimeConfig::default()
        },
    );
    mgr.register_model(
        make_desc("panic-ka0", ModelCapability::Embed, 4_000, Some(0)),
        loader,
    );

    let m = mgr.clone();
    let join = tokio::spawn(async move {
        let _lease = m
            .acquire(
                "panic-ka0",
                AcquireOptions {
                    keep_alive: Some(Duration::ZERO),
                    pin: false,
                },
            )
            .await
            .unwrap();
        panic!("panic with keep_alive=0 lease");
    })
    .await;
    assert!(join.is_err() && join.unwrap_err().is_panic());

    assert!(
        wait_until_fully_unloaded(&mgr, &driver.allocated_bytes, Duration::from_secs(2)).await,
        "panicked keep_alive=0 lease must auto-reclaim to 0 bytes"
    );
    assert_eq!(mgr.list_models()[0].state, ModelState::Unloaded);
    Ok(())
}

// ===========================================================================
// 5. ArtifactStore WAL Checkpoint, Concurrent Delete-While-List & JobManager (Tests 17-20)
// ===========================================================================

#[tokio::test]
async fn r17_artifact_store_wal_checkpoint_truncate_and_reopen_integrity() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let (kept_ids, deleted_ids) = {
        let store = ArtifactStore::open(tmp.path())?;
        let mut all = Vec::new();
        for i in 0..15_u8 {
            let cap = if i % 3 == 0 {
                ModelCapability::Embed
            } else if i % 3 == 1 {
                ModelCapability::Tts
            } else {
                ModelCapability::Svg
            };
            let meta = store
                .put_bytes_with_metadata(
                    cap,
                    &format!("model-{i}"),
                    "application/octet-stream",
                    "bin",
                    &format!("item-{i}"),
                    &[i; 128],
                    Some(serde_json::json!({ "idx": i })),
                )
                .await?;
            all.push((i, meta.id));
        }
        let mut deleted = Vec::new();
        let mut kept = Vec::new();
        for (i, id) in all {
            if i < 5 {
                store.delete(&id).await?;
                deleted.push(id);
            } else {
                kept.push((i, id));
            }
        }
        (kept, deleted)
    };

    // Force an explicit SQLite WAL TRUNCATE checkpoint before reopening
    {
        let conn = rusqlite::Connection::open(tmp.path().join("tensa.sqlite3"))?;
        let mut stmt = conn.prepare("PRAGMA wal_checkpoint(TRUNCATE);")?;
        let (busy, _log, _ckpt): (i64, i64, i64) =
            stmt.query_row([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
        assert_eq!(
            busy, 0,
            "WAL checkpoint should complete without busy frames"
        );
    }

    let reopened = ArtifactStore::open(tmp.path())?;
    assert_eq!(reopened.list_history_async(None, 50).await?.len(), 10);
    for id in &deleted_ids {
        assert!(matches!(
            reopened.get_async(id).await,
            Err(RuntimeError::ArtifactNotFound(_))
        ));
    }
    for (i, id) in &kept_ids {
        let (meta, path) = reopened.get_async(id).await?;
        assert_eq!(meta.title, format!("item-{i}"));
        assert_eq!(tokio::fs::read(&path).await?, vec![*i; 128]);
    }
    Ok(())
}

#[tokio::test]
async fn r18_artifact_store_concurrent_delete_while_list_and_get_safety() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = ArtifactStore::open(tmp.path())?;

    let mut ids = Vec::with_capacity(30);
    for i in 0..30_u8 {
        let m = store
            .put_bytes(
                ModelCapability::Embed,
                "embed-v1",
                "application/octet-stream",
                "bin",
                &format!("vec-{i}"),
                &[i; 64],
            )
            .await?;
        ids.push(m.id);
    }
    let shared_ids = Arc::new(ids);

    let mut handles = Vec::new();
    // 8 concurrent readers listing and fetching while deletions proceed
    for r in 0..8_usize {
        let s = store.clone();
        let ids_ref = Arc::clone(&shared_ids);
        handles.push(tokio::spawn(async move {
            for round in 0..10_usize {
                let hist = s
                    .list_history_async(Some(ModelCapability::Embed), 50)
                    .await?;
                assert!(hist.len() <= 30);
                let probe = &ids_ref[(r + round * 3) % ids_ref.len()];
                match s.get_async(probe).await {
                    Ok((meta, _)) => assert_eq!(meta.capability, ModelCapability::Embed),
                    Err(RuntimeError::ArtifactNotFound(_)) => {}
                    Err(other) => return Err(anyhow::Error::from(other)),
                }
            }
            anyhow::Ok(())
        }));
    }

    // 4 concurrent deleters racing over overlapping IDs (intentional double-delete races!)
    for d in 0..4_usize {
        let s = store.clone();
        let ids_ref = Arc::clone(&shared_ids);
        handles.push(tokio::spawn(async move {
            for i in 0..ids_ref.len() {
                let id = &ids_ref[(i + d * 7) % ids_ref.len()];
                match s.delete(id).await {
                    Ok(()) | Err(RuntimeError::ArtifactNotFound(_)) => {}
                    Err(other) => return Err(anyhow::Error::from(other)),
                }
            }
            anyhow::Ok(())
        }));
    }

    for h in handles {
        h.await??;
    }

    // Zero rows in SQLite and zero orphan blob files on disk
    assert!(store.list_history_async(None, 100).await?.is_empty());
    let mut rd = tokio::fs::read_dir(tmp.path().join("artifacts")).await?;
    assert!(rd.next_entry().await?.is_none());
    Ok(())
}

#[tokio::test]
async fn r19_artifact_store_unicode_title_truncation_and_extension_sanitization()
-> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = ArtifactStore::open(tmp.path())?;

    // Multibyte CJK + emoji title > 240 chars must truncate cleanly at char boundary (never panic)
    let long_title = "嵌入向量🚀".repeat(60); // 300 chars
    let meta = store
        .put_bytes(
            ModelCapability::Embed,
            "bge",
            "application/json",
            "  .JSON  ",
            &long_title,
            b"{}",
        )
        .await?;
    assert_eq!(meta.title.chars().count(), 240);
    assert_eq!(meta.extension, "json");

    // Invalid / traversal / oversized extensions must be rejected
    for bad_ext in [
        "",
        "...",
        "../sh",
        "a/b",
        "tar.gz",
        "ext_with_dash-1",
        "12345678901234567",
    ] {
        let err = store
            .put_bytes(
                ModelCapability::Embed,
                "bge",
                "application/octet-stream",
                bad_ext,
                "t",
                b"x",
            )
            .await;
        assert!(
            matches!(err, Err(RuntimeError::InvalidArgument(_))),
            "extension '{bad_ext}' must be rejected"
        );
    }
    Ok(())
}

#[tokio::test]
async fn r20_job_manager_broadcast_lag_and_multi_subscriber_terminal_immutability()
-> anyhow::Result<()> {
    let mgr = JobManager::new();
    let (rec, _tok) = mgr.create(ModelCapability::Embed, "bge-m3");
    let (_, mut fast_rx) = mgr.subscribe(&rec.id)?;
    let (_, mut slow_rx) = mgr.subscribe(&rec.id)?;

    // Push 80 updates (> JOB_EVENT_CAPACITY = 64) while fast_rx drains and slow_rx lags
    for step in 1..=80_u32 {
        let progress = (step as f32) / 80.0;
        mgr.update_progress(&rec.id, JobState::Running, progress, format!("step {step}"))?;
        let ev = fast_rx.try_recv()?;
        assert_eq!(ev.job.stage, format!("step {step}"));
    }
    mgr.complete(&rec.id, Some("art-final".to_owned()))?;

    // Slow subscriber observes Lagged without blocking writers, then can still read latest events
    assert!(matches!(
        slow_rx.try_recv(),
        Err(tokio::sync::broadcast::error::TryRecvError::Lagged(n)) if n > 0
    ));

    // Terminal immutability: all mutators after Completed must preserve Completed state & metadata
    let before = mgr.get(&rec.id)?;
    let after_prog = mgr.update_progress(&rec.id, JobState::Running, 0.2, "rewind")?;
    let after_patch = mgr.patch_metadata(&rec.id, serde_json::json!({"mutated": true}))?;
    let after_fail = mgr.fail(&rec.id, "late error")?;
    let after_cancel = mgr.cancel(&rec.id)?;
    for snap in [after_prog, after_patch, after_fail, after_cancel] {
        assert_eq!(snap.state, JobState::Completed);
        assert_eq!(snap.artifact_id, before.artifact_id);
        assert!(snap.error.is_none());
        assert!(snap.metadata.is_none());
    }
    Ok(())
}
