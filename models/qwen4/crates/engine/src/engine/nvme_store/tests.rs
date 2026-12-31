use super::{DEFAULT_MAX_SPILL_BYTES, NvmeColdStore, default_spill_dir};

#[test]
fn test_should_lazily_create_roundtrip_isolate_cow_forks_and_cleanup_on_drop() {
    let dir = default_spill_dir();
    let page_bytes = 40_960;
    let mut parent = NvmeColdStore::create_single(&dir, page_bytes, 16, DEFAULT_MAX_SPILL_BYTES)
        .expect("create cold store");
    // Lazy guarantee: zero spill files created before the first cold page is evicted!
    assert!(parent.spill_path().is_none());

    let page0: Vec<u8> = (0..page_bytes)
        .map(|i| (i.wrapping_mul(31) & 0xFF) as u8)
        .collect();
    let page3: Vec<u8> = (0..page_bytes)
        .map(|i| (i.wrapping_mul(17) & 0xFF) as u8)
        .collect();
    parent.write_page(0, &page0).expect("write page 0");
    let spill_path = parent
        .spill_path()
        .expect("spill file created on first write");
    assert!(spill_path.exists());
    parent.write_page(3, &page3).expect("write page 3");

    let mut buf = vec![0_u8; page_bytes];
    parent.read_page(0, &mut buf).expect("read page 0");
    assert_eq!(buf, page0);
    parent.read_page(3, &mut buf).expect("read page 3");
    assert_eq!(buf, page3);

    // CoW fork: zero disk copies, both see identical pages.
    let mut child = parent.fork_cow().expect("cow fork");
    assert_eq!(child.spill_path(), Some(spill_path.clone()));
    child.read_page(0, &mut buf).expect("child read page 0");
    assert_eq!(buf, page0);

    // Mutating page 0 in child allocates a fresh CoW slot without touching parent's page 0!
    let child_page0 = vec![0xA5_u8; page_bytes];
    child.write_page(0, &child_page0).expect("child cow write");
    assert_eq!(child.allocated_slots(), 3);

    parent.read_page(0, &mut buf).expect("parent still intact");
    assert_eq!(buf, page0);
    child.read_page(0, &mut buf).expect("child sees updated");
    assert_eq!(buf, child_page0);

    // Dropping parent keeps file alive while child lives.
    drop(parent);
    assert!(spill_path.exists());
    child
        .read_page(3, &mut buf)
        .expect("child reads page 3 after parent drop");
    assert_eq!(buf, page3);

    // Dropping final handle deletes temp spill file cleanly!
    drop(child);
    assert!(!spill_path.exists());
}

#[test]
fn test_should_enforce_max_file_bytes_and_reject_traversal() {
    let bad = std::path::Path::new("/tmp/../etc");
    assert!(NvmeColdStore::create_single(bad, 40_960, 4, DEFAULT_MAX_SPILL_BYTES).is_err());

    let dir = default_spill_dir();
    let mut store =
        NvmeColdStore::create_single(&dir, 40_960, 4, 40_960 * 2).expect("2-page cap store");
    let page = vec![1_u8; 40_960];
    store.write_page(0, &page).expect("slot 0");
    store.write_page(1, &page).expect("slot 1");
    assert!(store.write_page(2, &page).is_err());
}

#[test]
fn test_should_mount_readonly_base_isolate_cow_overlay_and_export_merged_snapshot() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let root = std::env::temp_dir().join(format!(
        "tensa-nvme-ro-test-{}-{nanos:x}",
        std::process::id()
    ));
    std::fs::create_dir_all(&root).expect("create test root");
    let spill_dir = root.join("spill");
    let snap1_file = root.join("snap1.spill");
    let snap2_file = root.join("snap2.spill");
    let page_bytes = 40_960;

    // 1. Write 2 layers into a live session and export via zero-copy fast path.
    let mut stores =
        NvmeColdStore::create_session_stores(&spill_dir, page_bytes, 8, 2, DEFAULT_MAX_SPILL_BYTES)
            .expect("create stores");
    let p_l0_0 = vec![0x11_u8; page_bytes];
    let p_l0_2 = vec![0x22_u8; page_bytes];
    let p_l1_1 = vec![0x33_u8; page_bytes];
    stores[0].write_page(0, &p_l0_0).expect("l0 p0");
    stores[0].write_page(2, &p_l0_2).expect("l0 p2");
    stores[1].write_page(1, &p_l1_1).expect("l1 p1");

    let refs: Vec<&NvmeColdStore> = stores.iter().collect();
    let (total_slots, maps) =
        NvmeColdStore::export_session_spill_file(&refs, &snap1_file).expect("export snap1");
    assert_eq!(total_slots, 3);
    assert!(snap1_file.exists());
    drop(stores); // Original temp spill file deleted; snap1_file must remain!
    assert!(snap1_file.exists());

    // 2. Mount snap1_file read-only with a lazy overlay: zero overlay file created on open!
    let map_slices: Vec<&[(u32, u64)]> = maps.iter().map(Vec::as_slice).collect();
    let mut mounted = NvmeColdStore::open_readonly_session(
        Some(&snap1_file),
        &spill_dir,
        page_bytes,
        8,
        &map_slices,
        DEFAULT_MAX_SPILL_BYTES,
    )
    .expect("open readonly");
    assert!(mounted[0].spill_path().is_none());

    let mut buf = vec![0_u8; page_bytes];
    mounted[0].read_page(0, &mut buf).expect("read base l0 p0");
    assert_eq!(buf, p_l0_0);
    mounted[1].read_page(1, &mut buf).expect("read base l1 p1");
    assert_eq!(buf, p_l1_1);

    // 3. Mutate page 0 & append page 4 -> goes to overlay without touching snap1_file!
    let p_l0_0_new = vec![0xAA_u8; page_bytes];
    let p_l0_4_new = vec![0xBB_u8; page_bytes];
    mounted[0].write_page(0, &p_l0_0_new).expect("cow write p0");
    mounted[0].write_page(4, &p_l0_4_new).expect("append p4");
    let overlay_path = mounted[0].spill_path().expect("overlay lazily created");
    assert!(overlay_path.exists());

    // Fork from mounted (base + overlay) works seamlessly.
    let forked0 = mounted[0].fork_cow().expect("fork mounted");
    forked0.read_page(0, &mut buf).expect("fork reads overlay");
    assert_eq!(buf, p_l0_0_new);
    forked0.read_page(2, &mut buf).expect("fork reads base");
    assert_eq!(buf, p_l0_2);

    // 4. Export merged (base + overlay) -> snap2_file (compacted 4 live slots)!
    let mrefs: Vec<&NvmeColdStore> = mounted.iter().collect();
    let (total2, maps2) =
        NvmeColdStore::export_session_spill_file(&mrefs, &snap2_file).expect("export snap2");
    assert_eq!(total2, 4);
    drop(forked0);
    drop(mounted);
    // Overlay deleted, BOTH snap1_file and snap2_file untouched!
    assert!(!overlay_path.exists());
    assert!(snap1_file.exists());
    assert!(snap2_file.exists());

    // Re-open snap1_file and prove page 0 is STILL the original 0x11!
    let reopened1 = NvmeColdStore::open_readonly_session(
        Some(&snap1_file),
        &spill_dir,
        page_bytes,
        8,
        &map_slices,
        DEFAULT_MAX_SPILL_BYTES,
    )
    .expect("reopen snap1");
    reopened1[0]
        .read_page(0, &mut buf)
        .expect("snap1 p0 intact");
    assert_eq!(buf, p_l0_0);

    // Re-open snap2_file and prove merged state has 0xAA on p0, 0x22 on p2, 0xBB on p4!
    let map2_slices: Vec<&[(u32, u64)]> = maps2.iter().map(Vec::as_slice).collect();
    let reopened2 = NvmeColdStore::open_readonly_session(
        Some(&snap2_file),
        &spill_dir,
        page_bytes,
        8,
        &map2_slices,
        DEFAULT_MAX_SPILL_BYTES,
    )
    .expect("reopen snap2");
    reopened2[0].read_page(0, &mut buf).expect("snap2 p0");
    assert_eq!(buf, p_l0_0_new);
    reopened2[0].read_page(2, &mut buf).expect("snap2 p2");
    assert_eq!(buf, p_l0_2);
    reopened2[0].read_page(4, &mut buf).expect("snap2 p4");
    assert_eq!(buf, p_l0_4_new);
    reopened2[1].read_page(1, &mut buf).expect("snap2 l1 p1");
    assert_eq!(buf, p_l1_1);

    drop(reopened1);
    drop(reopened2);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn test_should_serve_inflight_async_dirty_pages_without_read_after_write_race() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let root = std::env::temp_dir().join(format!(
        "tensa-nvme-async-test-{}-{nanos:x}",
        std::process::id()
    ));
    let spill_dir = root.join("spill");
    let export_file = root.join("exported.spill");
    let page_bytes = 40_960;

    let mut store =
        NvmeColdStore::create_single(&spill_dir, page_bytes, 32, DEFAULT_MAX_SPILL_BYTES)
            .expect("create async cold store");
    let mut buf = vec![0_u8; page_bytes];

    // Burst-write 24 pages and immediately read-after-write + overwrite page 0 while the
    // background worker is actively flushing dirty pages to disk.
    for lp in 0_u32..24 {
        let pattern = vec![(lp as u8).wrapping_mul(11).wrapping_add(3); page_bytes];
        store.write_page(lp, &pattern).expect("async write");
        store
            .read_page(lp, &mut buf)
            .expect("immediate read-after-write");
        assert_eq!(buf, pattern);
    }
    let updated_p0 = vec![0xEE_u8; page_bytes];
    store
        .write_page(0, &updated_p0)
        .expect("overwrite page 0 in flight");
    store.read_page(0, &mut buf).expect("read overwritten p0");
    assert_eq!(buf, updated_p0);

    // Export must flush all pending dirty writes and match every page byte-for-byte.
    let (total_slots, maps) = NvmeColdStore::export_session_spill_file(&[&store], &export_file)
        .expect("export flushed spill");
    assert_eq!(total_slots, 24);
    let map_slices: Vec<&[(u32, u64)]> = maps.iter().map(Vec::as_slice).collect();
    let reopened = NvmeColdStore::open_readonly_session(
        Some(&export_file),
        &spill_dir,
        page_bytes,
        32,
        &map_slices,
        DEFAULT_MAX_SPILL_BYTES,
    )
    .expect("reopen exported");
    reopened[0]
        .read_page(0, &mut buf)
        .expect("read exported p0");
    assert_eq!(buf, updated_p0);
    for lp in 1_u32..24 {
        let expected = vec![(lp as u8).wrapping_mul(11).wrapping_add(3); page_bytes];
        reopened[0].read_page(lp, &mut buf).expect("read exported");
        assert_eq!(buf, expected);
    }

    drop(reopened);
    drop(store);
    let _ = std::fs::remove_dir_all(&root);
}
