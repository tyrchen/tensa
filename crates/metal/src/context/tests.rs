#![allow(clippy::expect_used, clippy::disallowed_methods)]

use tensa_core::{Backend, MetalTier};

use super::{GpuProfile, MetalContext, library::PersistentArchive};

#[test]
fn test_should_classify_apple_silicon_gpu_profiles_accurately() {
    let m1_ultra = GpuProfile::from_device_caps("Apple M1 Ultra", false, false);
    assert_eq!(m1_ultra.tier, MetalTier::Metal2);
    assert!(!m1_ultra.has_nax);
    assert!(!m1_ultra.has_native_bf16);
    assert!(m1_ultra.is_wide_gpu);
    assert!(m1_ultra.is_ultra);

    let m2_max = GpuProfile::from_device_caps("Apple M2 Max", true, false);
    assert_eq!(m2_max.tier, MetalTier::Metal3);
    assert!(!m2_max.has_nax);
    assert!(m2_max.has_native_bf16);
    assert!(m2_max.is_wide_gpu);
    assert!(m2_max.is_max);

    let m5_pro = GpuProfile::from_device_caps("Apple M5 Pro", true, true);
    assert_eq!(m5_pro.tier, MetalTier::Metal4);
    assert!(m5_pro.has_nax);
    assert!(m5_pro.has_native_bf16);
    assert!(!m5_pro.is_wide_gpu);

    let m5_m3 = m5_pro.downgraded_to_metal3();
    assert_eq!(m5_m3.tier, MetalTier::Metal3);
    assert!(!m5_m3.has_nax);
}

#[test]
fn test_should_persist_reload_and_recover_corrupt_metal_binary_archive() {
    let Ok(ctx) = MetalContext::new() else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("tensa-mtl-arch-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    // Compile a tiny shader and attach a fresh binary archive in `dir`.
    let src = r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void v5_noop(device float* x [[buffer(0)]], uint id [[thread_position_in_grid]]) {
            if (id == 0u) x[0] = x[0] + 1.0f;
        }
    "#;
    let mut lib1 = ctx.compile_source("v5_arch_test", src).expect("compile");
    lib1.archive = PersistentArchive::open_or_create_in_dir(
        ctx.device(),
        &dir,
        "v5_arch_test",
        ctx.device_name(),
        ctx.gpu_profile().tier,
        src.as_bytes(),
    );
    assert!(lib1.archive.is_some());
    assert!(!lib1.archive_loaded_from_disk());
    let _ = lib1.pipeline("v5_noop").expect("compile pipeline 1");
    lib1.flush_archive();
    let arch_path = lib1.archive.as_ref().map(|a| a.path.clone()).expect("path");
    assert!(
        arch_path.is_file(),
        "binary archive must be persisted on disk"
    );
    drop(lib1);

    // Second load must attach the persisted binary archive cleanly from disk.
    let mut lib2 = ctx.compile_source("v5_arch_test", src).expect("compile 2");
    lib2.archive = PersistentArchive::open_or_create_in_dir(
        ctx.device(),
        &dir,
        "v5_arch_test",
        ctx.device_name(),
        ctx.gpu_profile().tier,
        src.as_bytes(),
    );
    assert!(lib2.archive_loaded_from_disk());
    let _ = lib2
        .pipeline("v5_noop")
        .expect("reload pipeline from archive");
    drop(lib2);

    // Corrupt the on-disk archive -> must silently recover & rebuild without failing!
    std::fs::write(&arch_path, b"corrupt-metal-archive-garbage").expect("write corrupt");
    let recovered = PersistentArchive::open_or_create_in_dir(
        ctx.device(),
        &dir,
        "v5_arch_test",
        ctx.device_name(),
        ctx.gpu_profile().tier,
        src.as_bytes(),
    );
    assert!(recovered.is_some());
    assert!(
        !recovered.as_ref().is_some_and(|a| a.loaded_from_disk),
        "corrupt archive must be discarded and rebuilt"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
