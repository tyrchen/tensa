use std::{
    any::Any,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use tensa_core::{DeviceKind, MetalTier};

use super::{AcquireOptions, MemoryDriver, ModelManager, RuntimeConfig, RuntimeEvent};
use crate::{
    error::{Result, RuntimeError},
    model::{LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelState},
};

#[derive(Debug)]
struct MockDriver {
    allocated: Arc<AtomicU64>,
    reclaim_calls: Arc<AtomicUsize>,
}

impl MockDriver {
    fn new() -> Self {
        Self {
            allocated: Arc::new(AtomicU64::new(0)),
            reclaim_calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl MemoryDriver for MockDriver {
    fn device_name(&self) -> String {
        "Mock GPU".to_owned()
    }
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::Metal
    }
    fn metal_tier(&self) -> Option<MetalTier> {
        Some(MetalTier::Metal4)
    }
    fn current_allocated_bytes(&self) -> u64 {
        self.allocated.load(Ordering::Relaxed)
    }
    fn recommended_max_working_set_bytes(&self) -> u64 {
        10_000
    }
    fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
        self.reclaim_calls.fetch_add(1, Ordering::Relaxed);
        f();
    }
}

#[derive(Debug)]
struct FakeModel {
    bytes: u64,
    caps: Vec<ModelCapability>,
    allocated: Arc<AtomicU64>,
}

impl Drop for FakeModel {
    fn drop(&mut self) {
        self.allocated.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

impl LoadedModel for FakeModel {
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
struct FakeLoader {
    allocated: Arc<AtomicU64>,
    load_calls: Arc<AtomicUsize>,
    delay: Duration,
}

impl ModelLoader for FakeLoader {
    fn load(&self, desc: &ModelDescriptor) -> Result<Box<dyn LoadedModel>> {
        self.load_calls.fetch_add(1, Ordering::Relaxed);
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        self.allocated
            .fetch_add(desc.estimated_bytes, Ordering::Relaxed);
        Ok(Box::new(FakeModel {
            bytes: desc.estimated_bytes,
            caps: desc.capabilities.clone(),
            allocated: Arc::clone(&self.allocated),
        }))
    }
}

fn desc(id: &str, bytes: u64) -> ModelDescriptor {
    ModelDescriptor {
        id: id.to_owned(),
        family: "mock".to_owned(),
        capabilities: vec![ModelCapability::Chat],
        estimated_bytes: bytes,
        source_path: None,
        default_keep_alive_s: None,
    }
}

#[test]
fn test_should_reject_duplicate_ids_without_replacing_the_original_slot() -> Result<()> {
    let driver = Arc::new(MockDriver::new());
    let manager = ModelManager::new(driver.clone(), RuntimeConfig::default());
    let loader = Arc::new(FakeLoader {
        allocated: Arc::clone(&driver.allocated),
        load_calls: Arc::new(AtomicUsize::new(0)),
        delay: Duration::ZERO,
    });
    manager.try_register_model(desc("original", 123), loader.clone())?;
    assert!(matches!(
        manager.try_register_model(desc("original", 456), loader.clone()),
        Err(RuntimeError::InvalidArgument(reason)) if reason.contains("original")
    ));
    assert!(
        matches!(manager.list_models().as_slice(), [model] if model.descriptor.estimated_bytes == 123)
    );

    manager.register_model(desc("original", 456), loader);
    assert!(
        matches!(manager.list_models().as_slice(), [model] if model.descriptor.estimated_bytes == 456)
    );
    Ok(())
}

#[tokio::test]
async fn test_should_coalesce_concurrent_cold_loads_with_singleflight() -> anyhow::Result<()> {
    let driver = Arc::new(MockDriver::new());
    let load_calls = Arc::new(AtomicUsize::new(0));
    let manager = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(10_000),
            ..RuntimeConfig::default()
        },
    );
    manager.register_model(
        desc("m1", 2_000),
        Arc::new(FakeLoader {
            allocated: Arc::clone(&driver.allocated),
            load_calls: Arc::clone(&load_calls),
            delay: Duration::from_millis(60),
        }),
    );

    let mut handles = Vec::new();
    for _ in 0..5 {
        let mgr = manager.clone();
        handles.push(tokio::spawn(async move {
            mgr.acquire("m1", AcquireOptions::default()).await
        }));
    }
    let mut leases = Vec::new();
    for h in handles {
        leases.push(h.await??);
    }
    assert_eq!(load_calls.load(Ordering::Relaxed), 1);
    assert_eq!(driver.current_allocated_bytes(), 2_000);
    drop(leases);

    assert!(manager.unload("m1").await?);
    assert_eq!(driver.current_allocated_bytes(), 0);
    assert_eq!(driver.reclaim_calls.load(Ordering::Relaxed), 1);
    Ok(())
}

#[tokio::test]
async fn test_should_evict_lru_idle_model_and_protect_leased_model() -> anyhow::Result<()> {
    let driver = Arc::new(MockDriver::new());
    let loader = Arc::new(FakeLoader {
        allocated: Arc::clone(&driver.allocated),
        load_calls: Arc::new(AtomicUsize::new(0)),
        delay: Duration::ZERO,
    });
    let manager = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(5_000),
            ..RuntimeConfig::default()
        },
    );
    manager.register_model(desc("a", 2_500), loader.clone());
    manager.register_model(desc("b", 2_500), loader.clone());
    manager.register_model(desc("c", 3_000), loader);

    let lease_a = manager.acquire("a", AcquireOptions::default()).await?;
    drop(lease_a);
    tokio::time::sleep(Duration::from_millis(15)).await;
    let lease_b = manager.acquire("b", AcquireOptions::default()).await?;

    // `b` is actively leased (2_500B), `a` is idle (2_500B). Loading `c` (3_000B) exceeds
    // 5_000B even after evicting `a` -> must fail with MemoryBudgetExceeded without touching
    // `b`.
    let err = manager
        .acquire("c", AcquireOptions::default())
        .await
        .expect_err("must reject when active leases consume budget");
    assert!(matches!(err, RuntimeError::MemoryBudgetExceeded { .. }));

    // Release `b`; now `a` (older) and `b` can both be evicted to fit `c`.
    drop(lease_b);
    let lease_c = manager.acquire("c", AcquireOptions::default()).await?;
    assert_eq!(driver.current_allocated_bytes(), 3_000);
    let states: Vec<(String, ModelState)> = manager
        .list_models()
        .into_iter()
        .map(|m| (m.descriptor.id, m.state))
        .collect();
    assert_eq!(
        states,
        vec![
            ("a".to_owned(), ModelState::Unloaded),
            ("b".to_owned(), ModelState::Unloaded),
            ("c".to_owned(), ModelState::Ready),
        ]
    );
    drop(lease_c);
    Ok(())
}

#[tokio::test]
async fn test_should_auto_unload_on_ttl_expiry_and_keep_alive_zero() -> anyhow::Result<()> {
    let driver = Arc::new(MockDriver::new());
    let loader = Arc::new(FakeLoader {
        allocated: Arc::clone(&driver.allocated),
        load_calls: Arc::new(AtomicUsize::new(0)),
        delay: Duration::ZERO,
    });
    let manager = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(10_000),
            default_keep_alive: Duration::from_millis(25),
            watchdog_interval: Duration::from_millis(10),
        },
    );
    manager.register_model(desc("ttl_model", 1_000), loader.clone());
    manager.register_model(desc("zero_model", 1_000), loader);

    let lease = manager
        .acquire("ttl_model", AcquireOptions::default())
        .await?;
    drop(lease);
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert_eq!(manager.sweep_expired().await, 1);
    assert_eq!(driver.current_allocated_bytes(), 0);

    let lease0 = manager
        .acquire(
            "zero_model",
            AcquireOptions {
                keep_alive: Some(Duration::ZERO),
                pin: false,
            },
        )
        .await?;
    assert_eq!(driver.current_allocated_bytes(), 1_000);
    drop(lease0);
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(driver.current_allocated_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn test_should_emit_first_load_and_reload_events() -> anyhow::Result<()> {
    let driver = Arc::new(MockDriver::new());
    let loader = Arc::new(FakeLoader {
        allocated: Arc::clone(&driver.allocated),
        load_calls: Arc::new(AtomicUsize::new(0)),
        delay: Duration::from_millis(10),
    });
    let manager = ModelManager::new(driver, RuntimeConfig::default());
    manager.register_model(desc("cold_model", 1_000), loader);

    let mut rx = manager.subscribe_events();
    let lease1 = manager
        .acquire("cold_model", AcquireOptions::default())
        .await?;
    drop(lease1);

    let ev1 = rx.recv().await?;
    let ev2 = rx.recv().await?;
    assert!(matches!(
        ev1,
        RuntimeEvent::ModelLoading {
            ref model_id,
            first_load: true,
            ..
        } if model_id == "cold_model"
    ));
    assert!(matches!(
        ev2,
        RuntimeEvent::ModelLoaded {
            ref model_id,
            first_load: true,
            ..
        } if model_id == "cold_model"
    ));

    let _ = manager.unload("cold_model").await?;
    let _unloaded = rx.recv().await?;

    let lease2 = manager
        .acquire("cold_model", AcquireOptions::default())
        .await?;
    drop(lease2);
    let ev3 = rx.recv().await?;
    let ev4 = rx.recv().await?;
    assert!(matches!(
        ev3,
        RuntimeEvent::ModelLoading {
            ref model_id,
            first_load: false,
            ..
        } if model_id == "cold_model"
    ));
    assert!(matches!(
        ev4,
        RuntimeEvent::ModelLoaded {
            ref model_id,
            first_load: false,
            ..
        } if model_id == "cold_model"
    ));
    Ok(())
}

#[tokio::test]
async fn test_should_acquire_composite_models_atomically_and_reject_over_budget()
-> anyhow::Result<()> {
    let driver = Arc::new(MockDriver::new());
    let loader = Arc::new(FakeLoader {
        allocated: Arc::clone(&driver.allocated),
        load_calls: Arc::new(AtomicUsize::new(0)),
        delay: Duration::ZERO,
    });
    let manager = ModelManager::new(
        driver.clone(),
        RuntimeConfig {
            memory_budget_bytes: Some(3_000),
            ..RuntimeConfig::default()
        },
    );
    manager.register_model(desc("atd", 1_000), loader.clone());
    manager.register_model(desc("thinker", 1_500), loader.clone());
    manager.register_model(desc("tts", 500), loader.clone());
    manager.register_model(desc("huge", 2_000), loader);

    // 1000 + 1500 + 500 = 3000 fits exactly -> all 3 loaded and co-resident.
    let leases = manager
        .acquire_composite(&["atd", "thinker", "tts"], AcquireOptions::default())
        .await?;
    assert_eq!(leases.len(), 3);
    assert_eq!(driver.current_allocated_bytes(), 3_000);
    drop(leases);

    // 1500 + 2000 = 3500 > 3000 -> rejected BEFORE loading `huge`!
    let err = manager
        .acquire_composite(&["thinker", "huge"], AcquireOptions::default())
        .await;
    assert!(matches!(
        err,
        Err(RuntimeError::MemoryBudgetExceeded { .. })
    ));
    Ok(())
}

#[tokio::test]
async fn test_live_telemetry_caps_effective_budget_and_blocks_under_pressure() -> anyhow::Result<()>
{
    #[derive(Debug)]
    struct TelemetryMockDriver {
        allocated: Arc<AtomicU64>,
        telemetry: Arc<std::sync::Mutex<tensa_core::MemoryTelemetry>>,
    }
    impl MemoryDriver for TelemetryMockDriver {
        fn device_name(&self) -> String {
            "TelemetryMock".to_owned()
        }
        fn device_kind(&self) -> DeviceKind {
            DeviceKind::Metal
        }
        fn metal_tier(&self) -> Option<MetalTier> {
            Some(MetalTier::Metal4)
        }
        fn current_allocated_bytes(&self) -> u64 {
            self.allocated.load(Ordering::Relaxed)
        }
        fn recommended_max_working_set_bytes(&self) -> u64 {
            48 * 1024 * 1024 * 1024
        }
        fn memory_telemetry(&self) -> Option<tensa_core::MemoryTelemetry> {
            Some(*self.telemetry.lock().expect("lock telemetry"))
        }
        fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
            f();
        }
    }

    const GIB: u64 = 1024 * 1024 * 1024;
    let tel_state = Arc::new(std::sync::Mutex::new(tensa_core::MemoryTelemetry {
        total_bytes: 64 * GIB,
        // 18 GiB available - 7.68 GiB OS reserve = ~10.32 GiB safe available.
        available_bytes: 18 * GIB,
        wired_bytes: 6 * GIB,
        wired_limit_bytes: 48 * GIB,
        device_allocated_bytes: 0,
        recommended_working_set_bytes: 48 * GIB,
        pressure: tensa_core::MemoryPressure::Normal,
        unified_memory: true,
    }));
    let allocated = Arc::new(AtomicU64::new(0));
    let driver = Arc::new(TelemetryMockDriver {
        allocated: Arc::clone(&allocated),
        telemetry: Arc::clone(&tel_state),
    });
    let loader = Arc::new(FakeLoader {
        allocated: Arc::clone(&allocated),
        load_calls: Arc::new(AtomicUsize::new(0)),
        delay: Duration::ZERO,
    });

    // Static budget is 37 GiB, but live OS safe available is only ~10.3 GiB.
    let manager = ModelManager::new(
        driver,
        RuntimeConfig {
            memory_budget_bytes: Some(37 * GIB),
            ..RuntimeConfig::default()
        },
    );
    manager.register_model(desc("small_8g", 8 * GIB), loader.clone());
    manager.register_model(desc("big_20g", 20 * GIB), loader);

    let status = manager.status();
    assert!(status.system_available_bytes.is_some());
    assert_eq!(status.memory_pressure.as_deref(), Some("normal"));
    assert!(status.effective_budget_bytes.expect("eff") < 11 * GIB);

    // 20 GiB exceeds live safe available (~10.3 GiB) -> gracefully rejected!
    let err = manager.acquire("big_20g", AcquireOptions::default()).await;
    assert!(matches!(
        err,
        Err(RuntimeError::MemoryBudgetExceeded { .. })
    ));

    // 8 GiB fits within ~10.3 GiB safe available -> succeeds.
    let lease = manager
        .acquire("small_8g", AcquireOptions::default())
        .await?;
    drop(lease);
    let _ = manager.unload("small_8g").await?;

    // Under Warning pressure, even 8 GiB is rejected immediately.
    tel_state.lock().expect("lock").pressure = tensa_core::MemoryPressure::Warning;
    let warn_err = manager.acquire("small_8g", AcquireOptions::default()).await;
    assert!(matches!(
        warn_err,
        Err(RuntimeError::MemoryBudgetExceeded { .. })
    ));

    // Proactively evicts idle model under Warning pressure even with long TTL.
    tel_state.lock().expect("lock").pressure = tensa_core::MemoryPressure::Normal;
    let lease_idle = manager
        .acquire(
            "small_8g",
            AcquireOptions {
                keep_alive: Some(Duration::from_secs(3600)),
                pin: false,
            },
        )
        .await?;
    drop(lease_idle);

    assert_eq!(manager.sweep_under_memory_pressure().await, 0);

    tel_state.lock().expect("lock").pressure = tensa_core::MemoryPressure::Warning;
    assert_eq!(manager.sweep_under_memory_pressure().await, 1);
    assert_eq!(allocated.load(Ordering::Relaxed), 0);
    Ok(())
}
