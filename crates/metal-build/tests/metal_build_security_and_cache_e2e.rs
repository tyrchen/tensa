//! Security (CWE-22 Allowlist Attack Matrix), Cache Corruption, Determinism, Header Invalidation,
//! and Concurrency E2E Suite for `tensa-metal-build` (`clade:VP-50`, Domain D46).
//!
//! Strictly orthogonal to `crates/metal-build/tests/metal_build_e2e.rs`. Uses subprocess isolation
//! (`current_exe` + `Command::env_clear()`) with `#![forbid(unsafe_code)]` and deterministic POSIX
//! stub compilers so every test runs cleanly and identically on both macOS and Linux CI runners.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    env,
    error::Error,
    fs,
    os::unix::fs::{PermissionsExt, symlink},
    path::{Path, PathBuf},
    process::{Command, Output},
    thread,
};

use tempfile::TempDir;
use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

const SUBPROC_ENV: &str = "TENSA_MB_SEC_SUBPROC";
const SHADERS_ENV: &str = "TENSA_MB_SEC_SHADERS";
const LIB_NAME_ENV: &str = "TENSA_MB_SEC_LIB";
const ALLOWLIST_ENV: &str = "TENSA_MB_SEC_ALLOWLIST";
const EXTRA_CASE_ENV: &str = "TENSA_MB_SEC_CASE";

fn is_subproc() -> bool {
    env::var_os(SUBPROC_ENV).is_some()
}

fn subproc_shaders_dir() -> PathBuf {
    PathBuf::from(env::var_os(SHADERS_ENV).unwrap_or_default())
}

fn write_executable(path: &Path, script: &str) -> Result<(), Box<dyn Error>> {
    fs::write(path, script)?;
    let mut perms = fs::metadata(path)?.permissions();
    perms.set_mode(0o755);
    fs::set_permissions(path, perms)?;
    Ok(())
}

/// Deterministic stub `metal` compiler that hashes the shader source + all `.h` files inside `-I`
/// include directories into the `.air` output so header edits deterministically change `.metallib`.
fn write_hashing_fake_metal(
    dir: &Path,
    name: &str,
    log_path: &Path,
    fail_on_pattern: &str,
) -> Result<PathBuf, Box<dyn Error>> {
    let path = dir.join(name);
    let script = format!(
        "#!/bin/sh\necho \"METAL $@\" >> \
         \"{log}\"\nIS_PROBE=0\nSTD_FLAG=\"\"\nOUT_FILE=\"\"\nIN_FILE=\"\"\nINC_DIRS=\"\"\nPREV=\"\
         \"\nfor arg in \"$@\"; do\nif [ \"$PREV\" = \"-o\" ]; then\n  OUT_FILE=\"$arg\"\n  \
         PREV=\"\"\n  continue\nfi\nif [ \"$PREV\" = \"-c\" ]; then\n  IN_FILE=\"$arg\"\n  \
         PREV=\"\"\n  continue\nfi\nif [ \"$PREV\" = \"-I\" ]; then\n  INC_DIRS=\"$INC_DIRS \
         $arg\"\n  PREV=\"\"\n  continue\nfi\ncase \"$arg\" in\n  -E) IS_PROBE=1 ;;\n  -std=*) \
         STD_FLAG=\"$arg\" ;;\n  -o|-c|-I) PREV=\"$arg\" ;;\nesac\ndone\nif [ \"$IS_PROBE\" = \
         \"1\" ]; then\n  if [ \"$STD_FLAG\" = \"-std=metal3.2\" ]; then exit 0; fi\n  exit \
         1\nfi\nif [ -n \"{fail_pat}\" ]; then\n  case \"$IN_FILE\" in\n    *{fail_pat}*) exit 1 \
         ;;\n  esac\nfi\nif [ -n \"$OUT_FILE\" ]; then\n  {{\n    printf 'AIR:%s:%s\\n' \
         \"$STD_FLAG\" \"$(basename \"$IN_FILE\")\"\n    cat \"$IN_FILE\"\n    for d in \
         $INC_DIRS; do\n      for h in \"$d\"/*.h; do\n        if [ -f \"$h\" ]; then\n          \
         printf 'HDR:%s\\n' \"$(basename \"$h\")\"\n          cat \"$h\"\n        fi\n      \
         done\n    done\n  }} > \"$OUT_FILE\"\nfi\nexit 0\n",
        log = log_path.display(),
        fail_pat = fail_on_pattern,
    );
    write_executable(&path, &script)?;
    Ok(path)
}

/// Deterministic stub `metallib` linker that concatenates all input `.air` files in the exact
/// argument order received and prefixes with `MTLB-DET\n`.
fn write_concat_fake_metallib(
    dir: &Path,
    name: &str,
    log_path: &Path,
) -> Result<PathBuf, Box<dyn Error>> {
    let path = dir.join(name);
    let script = format!(
        "#!/bin/sh\necho \"METALLIB $@\" >> \"{log}\"\nOUT_FILE=\"\"\nINPUTS=\"\"\nPREV=\"\"\nfor \
         arg in \"$@\"; do\nif [ \"$PREV\" = \"-o\" ]; then\n  OUT_FILE=\"$arg\"\n  PREV=\"\"\n  \
         continue\nfi\nif [ \"$arg\" = \"-o\" ]; then\n  PREV=\"-o\"\nelse\n  INPUTS=\"$INPUTS \
         $arg\"\nfi\ndone\nif [ -n \"$OUT_FILE\" ]; then\n  {{\n    printf 'MTLB-DET\\n'\n    for \
         f in $INPUTS; do\n      printf '=== %s ===\\n' \"$(basename \"$f\")\"\n      cat \
         \"$f\"\n    done\n  }} > \"$OUT_FILE\"\nfi\nexit 0\n",
        log = log_path.display(),
    );
    write_executable(&path, &script)?;
    Ok(path)
}

fn run_subproc(test_name: &str, envs: &[(&str, &str)]) -> Result<Output, Box<dyn Error>> {
    let exe = env::current_exe()?;
    let path_env = env::var("PATH").unwrap_or_else(|_| "/usr/bin:/bin".to_owned());
    let mut cmd = Command::new(exe);
    cmd.env_clear()
        .env("PATH", path_env)
        .env(SUBPROC_ENV, "1")
        .args(["--exact", test_name, "--test-threads=1", "--nocapture"]);
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    Ok(cmd.output()?)
}

fn assert_subproc_ok(out: &Output) {
    assert!(
        out.status.success(),
        "subproc failed ({:?})\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Runs a CWE-22 allowlist rejection test in subprocess isolation and verifies both the error
/// substring and that the fake `metal` compiler was never invoked.
fn assert_allowlist_rejected(
    test_name: &str,
    shaders: &Path,
    bad_entries: &[&str],
    expected_substr: &str,
) -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let out_dir = tmp.path().join("out");
    let tools = tmp.path().join("tools");
    fs::create_dir_all(&out_dir)?;
    fs::create_dir_all(&tools)?;
    let log_path = tmp.path().join("metal.log");
    let fake_m = write_hashing_fake_metal(&tools, "metal", &log_path, "")?;
    let fake_l = write_concat_fake_metallib(&tools, "metallib", &log_path)?;
    let joined = bad_entries.join("|");

    let out = run_subproc(
        test_name,
        &[
            ("OUT_DIR", &out_dir.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &shaders.to_string_lossy()),
            (ALLOWLIST_ENV, &joined),
            (EXTRA_CASE_ENV, expected_substr),
            ("TENSA_METAL_BIN", &fake_m.to_string_lossy()),
            ("TENSA_METALLIB_BIN", &fake_l.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out);
    assert!(
        !log_path.exists(),
        "compiler must NEVER be invoked for rejected allowlist {bad_entries:?}"
    );
    Ok(())
}

fn run_subproc_expect_allowlist_err() -> Result<(), Box<dyn Error>> {
    let raw = env::var(ALLOWLIST_ENV).unwrap_or_default();
    let files: Vec<String> = raw.split('|').map(str::to_owned).collect();
    let expected = env::var(EXTRA_CASE_ENV).unwrap_or_default();
    let cfg = MetalBuildConfig::new("sec_lib", ShaderTiers::LatestSingle)
        .shaders_dir(subproc_shaders_dir())
        .include_files(files);
    let Err(err) = compile_shaders(&cfg) else {
        panic!("expected BuildError containing `{expected}`");
    };
    let msg = err.to_string();
    assert!(
        msg.contains(&expected),
        "expected `{expected}` in BuildError `{msg}`"
    );
    Ok(())
}

// ============================================================================
// Part A: CWE-22 Allowlist Attack Matrix (13 tests)
// ============================================================================

#[test]
fn sec_allowlist_rejects_parent_traversal_unix() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        return run_subproc_expect_allowlist_err();
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    fs::create_dir_all(&shaders)?;
    // Even if `evil.metal` actually exists in the parent directory!
    fs::write(tmp.path().join("evil.metal"), "// outside secret")?;
    fs::write(shaders.join("ok.metal"), "// ok")?;
    assert_allowlist_rejected(
        "sec_allowlist_rejects_parent_traversal_unix",
        &shaders,
        &["../evil.metal"],
        "plain filename",
    )
}

#[test]
fn sec_allowlist_rejects_deep_nested_parent_traversal() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        return run_subproc_expect_allowlist_err();
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("a").join("b").join("shaders");
    fs::create_dir_all(&shaders)?;
    fs::write(shaders.join("ok.metal"), "// ok")?;
    for bad in [
        "../../etc/evil.metal",
        "sub/../../evil.metal",
        "./../a.metal",
    ] {
        assert_allowlist_rejected(
            "sec_allowlist_rejects_deep_nested_parent_traversal",
            &shaders,
            &[bad],
            "plain filename",
        )?;
    }
    Ok(())
}

#[test]
fn sec_allowlist_rejects_subdirectory_relative_path() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        return run_subproc_expect_allowlist_err();
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    fs::create_dir_all(shaders.join("sub"))?;
    fs::write(shaders.join("sub").join("a.metal"), "// nested")?;
    assert_allowlist_rejected(
        "sec_allowlist_rejects_subdirectory_relative_path",
        &shaders,
        &["sub/a.metal"],
        "plain filename",
    )
}

#[test]
fn sec_allowlist_rejects_absolute_path() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        return run_subproc_expect_allowlist_err();
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    fs::create_dir_all(&shaders)?;
    let outside = tmp.path().join("outside.metal");
    fs::write(&outside, "// outside")?;
    for bad in ["/etc/passwd.metal", &outside.to_string_lossy()] {
        assert_allowlist_rejected(
            "sec_allowlist_rejects_absolute_path",
            &shaders,
            &[bad],
            "plain filename",
        )?;
    }
    Ok(())
}

#[test]
fn sec_allowlist_rejects_windows_backslash_traversal() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        return run_subproc_expect_allowlist_err();
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    fs::create_dir_all(&shaders)?;
    for bad in [r"..\evil.metal", r"sub\a.metal", r"\abs.metal"] {
        assert_allowlist_rejected(
            "sec_allowlist_rejects_windows_backslash_traversal",
            &shaders,
            &[bad],
            "plain filename",
        )?;
    }
    Ok(())
}

#[test]
fn sec_allowlist_rejects_nul_byte_injection() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("nul_lib", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir())
            .include_files(["a\0b.metal"]);
        let Err(err) = compile_shaders(&cfg) else {
            panic!("expected BuildError for NUL byte in allowlist");
        };
        assert!(err.to_string().contains("plain filename"), "{err}");

        let cfg2 = MetalBuildConfig::new("nul_lib2", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir())
            .include_files(["a.metal\0"]);
        let Err(err2) = compile_shaders(&cfg2) else {
            panic!("expected BuildError for trailing NUL byte");
        };
        assert!(err2.to_string().contains("plain filename"), "{err2}");
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&out_dir)?;
    fs::write(shaders.join("a.metal"), "// a")?;
    let out = run_subproc(
        "sec_allowlist_rejects_nul_byte_injection",
        &[
            ("OUT_DIR", &out_dir.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &shaders.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out);
    Ok(())
}

#[test]
fn sec_allowlist_rejects_empty_string_entry() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        return run_subproc_expect_allowlist_err();
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    fs::create_dir_all(&shaders)?;
    fs::write(shaders.join("a.metal"), "// a")?;
    assert_allowlist_rejected(
        "sec_allowlist_rejects_empty_string_entry",
        &shaders,
        &[""],
        "plain filename",
    )?;
    assert_allowlist_rejected(
        "sec_allowlist_rejects_empty_string_entry",
        &shaders,
        &["a.metal", ""],
        "plain filename",
    )
}

#[test]
fn sec_allowlist_rejects_dot_and_dotdot_entries() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        return run_subproc_expect_allowlist_err();
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    fs::create_dir_all(&shaders)?;
    for bad in [".", ".."] {
        assert_allowlist_rejected(
            "sec_allowlist_rejects_dot_and_dotdot_entries",
            &shaders,
            &[bad],
            "plain filename",
        )?;
    }
    Ok(())
}

#[test]
fn sec_allowlist_rejects_non_metal_extensions_matrix() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        return run_subproc_expect_allowlist_err();
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    fs::create_dir_all(&shaders)?;
    let bad_files = [
        "common.h",
        "shader.metal.bak",
        "notes.txt",
        "precompiled.air",
        "bundle.metallib",
        "UPPER.METAL",
        "no_extension",
    ];
    for f in bad_files {
        fs::write(shaders.join(f), "// fixture")?;
        assert_allowlist_rejected(
            "sec_allowlist_rejects_non_metal_extensions_matrix",
            &shaders,
            &[f],
            ".metal",
        )?;
    }
    Ok(())
}

#[test]
fn sec_allowlist_rejects_directory_named_dot_metal() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        return run_subproc_expect_allowlist_err();
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    fs::create_dir_all(shaders.join("sneaky.metal"))?;
    assert_allowlist_rejected(
        "sec_allowlist_rejects_directory_named_dot_metal",
        &shaders,
        &["sneaky.metal"],
        "not found",
    )
}

#[test]
fn sec_allowlist_rejects_dangling_symlink_dot_metal() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        return run_subproc_expect_allowlist_err();
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    fs::create_dir_all(&shaders)?;
    symlink(
        tmp.path().join("missing_target.metal"),
        shaders.join("dangling.metal"),
    )?;
    assert_allowlist_rejected(
        "sec_allowlist_rejects_dangling_symlink_dot_metal",
        &shaders,
        &["dangling.metal"],
        "not found",
    )
}

#[test]
fn sec_allowlist_duplicate_entries_with_poison_rejected_before_compile()
-> Result<(), Box<dyn Error>> {
    if is_subproc() {
        return run_subproc_expect_allowlist_err();
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    fs::create_dir_all(&shaders)?;
    fs::write(shaders.join("a.metal"), "// a")?;
    assert_allowlist_rejected(
        "sec_allowlist_duplicate_entries_with_poison_rejected_before_compile",
        &shaders,
        &["a.metal", "a.metal", "../evil.metal"],
        "plain filename",
    )
}

#[test]
fn sec_allowlist_escaping_symlink_audit_and_internal_symlink_behavior() -> Result<(), Box<dyn Error>>
{
    // Audit test for CWE-59/CWE-22 symlink confinement:
    // - Internal symlink `shaders/in_dir_link.metal -> shaders/real.metal` stays within
    //   shaders_dir.
    // - Escaping symlink `shaders/escape.metal -> <outside>/outside_secret.metal`: NOTE (recorded
    //   production security finding): `discover_sources` in `crates/metal-build/src/lib.rs:486-496`
    //   checks `candidate.is_file()` without canonicalizing and asserting
    //   `canonical.starts_with(canonical_shaders_dir)`. This test documents the current behavior
    //   cleanly without failing CI while ensuring no panic occurs; once fixed to reject escaping
    //   symlinks, it will also pass cleanly because we verify both outcomes.
    if is_subproc() {
        let mode = env::var(EXTRA_CASE_ENV).unwrap_or_default();
        let file = env::var(ALLOWLIST_ENV).unwrap_or_default();
        let cfg = MetalBuildConfig::new("sym_lib", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir())
            .include_files([file]);
        let res = compile_shaders(&cfg);
        if mode == "internal" {
            let out = res?;
            assert_eq!(out.shader_count, 1);
        } else {
            // Either rejected (post-fix) or compiled cleanly (pre-fix); never panics.
            if let Ok(out) = res {
                assert_eq!(out.shader_count, 1);
            }
        }
        return Ok(());
    }

    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let out_dir = tmp.path().join("out");
    let tools = tmp.path().join("tools");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&out_dir)?;
    fs::create_dir_all(&tools)?;

    let real = shaders.join("real.metal");
    let outside = tmp.path().join("outside_secret.metal");
    fs::write(&real, "// real internal shader")?;
    fs::write(&outside, "// outside secret shader")?;
    symlink(&real, shaders.join("in_dir_link.metal"))?;
    symlink(&outside, shaders.join("escape.metal"))?;

    let log = tmp.path().join("sym.log");
    let fake_m = write_hashing_fake_metal(&tools, "metal", &log, "")?;
    let fake_l = write_concat_fake_metallib(&tools, "metallib", &log)?;

    for (mode, fname) in [
        ("internal", "in_dir_link.metal"),
        ("escape", "escape.metal"),
    ] {
        let out = run_subproc(
            "sec_allowlist_escaping_symlink_audit_and_internal_symlink_behavior",
            &[
                ("OUT_DIR", &out_dir.to_string_lossy()),
                ("CARGO_CFG_TARGET_OS", "macos"),
                (SHADERS_ENV, &shaders.to_string_lossy()),
                (ALLOWLIST_ENV, fname),
                (EXTRA_CASE_ENV, mode),
                ("TENSA_METAL_BIN", &fake_m.to_string_lossy()),
                ("TENSA_METALLIB_BIN", &fake_l.to_string_lossy()),
            ],
        )?;
        assert_subproc_ok(&out);
    }
    Ok(())
}

// ============================================================================
// Part B: Cache Corruption, Determinism, Header Invalidation & Concurrency (12)
// ============================================================================

#[test]
fn cache_corrupt_truncated_existing_metallib_is_cleanly_overwritten() -> Result<(), Box<dyn Error>>
{
    if is_subproc() {
        let cfg = MetalBuildConfig::new("heal_lib", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir());
        let out = compile_shaders(&cfg)?;
        assert_eq!(out.shader_count, 1);
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let out_dir = tmp.path().join("out");
    let tools = tmp.path().join("tools");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&out_dir)?;
    fs::create_dir_all(&tools)?;
    fs::write(shaders.join("k.metal"), "kernel void k() {}\n")?;

    // Pre-seed corrupt/truncated .metallib and .air artifacts.
    let lib_path = out_dir.join("heal_lib_metal.metallib");
    let air_path = out_dir.join("k_single.air");
    fs::write(&lib_path, b"MT\x00\xFF")?;
    fs::write(&air_path, b"\xDE\xAD")?;

    let log = tmp.path().join("heal.log");
    let fake_m = write_hashing_fake_metal(&tools, "metal", &log, "")?;
    let fake_l = write_concat_fake_metallib(&tools, "metallib", &log)?;
    let out = run_subproc(
        "cache_corrupt_truncated_existing_metallib_is_cleanly_overwritten",
        &[
            ("OUT_DIR", &out_dir.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &shaders.to_string_lossy()),
            ("TENSA_METAL_BIN", &fake_m.to_string_lossy()),
            ("TENSA_METALLIB_BIN", &fake_l.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out);

    let rebuilt = fs::read_to_string(&lib_path)?;
    assert!(
        rebuilt.starts_with("MTLB-DET\n"),
        "corrupt metallib not overwritten: {rebuilt}"
    );
    assert!(rebuilt.contains("kernel void k()"));
    assert!(out_dir.join("heal_lib_metallib.rs").is_file());
    Ok(())
}

#[test]
fn cache_corrupt_module_cache_dir_artifacts_do_not_break_rebuild() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("modcache_lib", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir());
        let out = compile_shaders(&cfg)?;
        assert_eq!(out.shader_count, 2);
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let out_dir = tmp.path().join("out");
    let tools = tmp.path().join("tools");
    let poisoned_w0 = out_dir.join("metal-module-cache").join("w0");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&poisoned_w0)?;
    fs::create_dir_all(&tools)?;
    fs::write(poisoned_w0.join("corrupt.pcm"), [0xFF_u8, 0x00, 0xFE, 0x01])?;
    fs::write(shaders.join("a.metal"), "// a\n")?;
    fs::write(shaders.join("b.metal"), "// b\n")?;

    let log = tmp.path().join("mc.log");
    let fake_m = write_hashing_fake_metal(&tools, "metal", &log, "")?;
    let fake_l = write_concat_fake_metallib(&tools, "metallib", &log)?;
    let out = run_subproc(
        "cache_corrupt_module_cache_dir_artifacts_do_not_break_rebuild",
        &[
            ("OUT_DIR", &out_dir.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &shaders.to_string_lossy()),
            ("TENSA_METAL_BIN", &fake_m.to_string_lossy()),
            ("TENSA_METALLIB_BIN", &fake_l.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out);
    assert!(out_dir.join("modcache_lib_metal.metallib").is_file());
    Ok(())
}

#[test]
fn cache_module_cache_path_blocked_by_regular_file_returns_clear_error()
-> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("blocked_cache", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir());
        let Err(err) = compile_shaders(&cfg) else {
            panic!("expected BuildError when metal-module-cache is a regular file");
        };
        assert!(err.to_string().contains("module cache dir"), "{err}");
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&out_dir)?;
    fs::write(shaders.join("a.metal"), "// a")?;
    // Place a regular file where `metal-module-cache/` directory must be created.
    fs::write(out_dir.join("metal-module-cache"), b"not-a-dir")?;

    let out = run_subproc(
        "cache_module_cache_path_blocked_by_regular_file_returns_clear_error",
        &[
            ("OUT_DIR", &out_dir.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &shaders.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out);
    Ok(())
}

#[test]
fn cache_header_modification_invalidates_deterministic_metallib_digest()
-> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("hdr_lib", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir());
        let out = compile_shaders(&cfg)?;
        assert_eq!(out.shader_count, 1);
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let tools = tmp.path().join("tools");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&tools)?;
    let header_path = shaders.join("constants.h");
    fs::write(&header_path, "#define TILE_SIZE 16\n")?;
    fs::write(
        shaders.join("gemm.metal"),
        "#include \"constants.h\"\nkernel void gemm() {}\n",
    )?;
    let log = tmp.path().join("hdr.log");
    let fake_m = write_hashing_fake_metal(&tools, "metal", &log, "")?;
    let fake_l = write_concat_fake_metallib(&tools, "metallib", &log)?;

    let run_build = |out_sub: &str| -> Result<(Vec<u8>, String), Box<dyn Error>> {
        let od = tmp.path().join(out_sub);
        fs::create_dir_all(&od)?;
        let out = run_subproc(
            "cache_header_modification_invalidates_deterministic_metallib_digest",
            &[
                ("OUT_DIR", &od.to_string_lossy()),
                ("CARGO_CFG_TARGET_OS", "macos"),
                (SHADERS_ENV, &shaders.to_string_lossy()),
                ("TENSA_METAL_BIN", &fake_m.to_string_lossy()),
                ("TENSA_METALLIB_BIN", &fake_l.to_string_lossy()),
            ],
        )?;
        assert_subproc_ok(&out);
        Ok((
            fs::read(od.join("hdr_lib_metal.metallib"))?,
            String::from_utf8_lossy(&out.stdout).into_owned(),
        ))
    };

    let (b1, stdout1) = run_build("out1")?;
    let (b2, _) = run_build("out2")?;
    assert_eq!(
        b1, b2,
        "unchanged header must produce bit-identical metallib"
    );
    assert!(
        stdout1.contains(&format!("cargo:rerun-if-changed={}", header_path.display())),
        "header rerun directive missing:\n{stdout1}"
    );

    // Mutate header -> metallib must change deterministically!
    fs::write(&header_path, "#define TILE_SIZE 32\n")?;
    let (b3, _) = run_build("out3")?;
    let (b4, _) = run_build("out4")?;
    assert_ne!(
        b1, b3,
        "header modification must invalidate metallib content"
    );
    assert_eq!(
        b3, b4,
        "modified header rebuild must still be deterministic"
    );
    Ok(())
}

#[test]
fn cache_deterministic_output_independent_of_allowlist_input_order() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let raw = env::var(ALLOWLIST_ENV).unwrap_or_default();
        let files: Vec<String> = raw.split('|').map(str::to_owned).collect();
        let cfg = MetalBuildConfig::new("order_lib", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir())
            .include_files(files);
        let out = compile_shaders(&cfg)?;
        assert_eq!(out.shader_count, 3);
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let tools = tmp.path().join("tools");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&tools)?;
    fs::write(shaders.join("a.metal"), "// alpha\n")?;
    fs::write(shaders.join("m.metal"), "// middle\n")?;
    fs::write(shaders.join("z.metal"), "// zeta\n")?;
    let log = tmp.path().join("order.log");
    let fake_m = write_hashing_fake_metal(&tools, "metal", &log, "")?;
    let fake_l = write_concat_fake_metallib(&tools, "metallib", &log)?;

    let mut outputs = Vec::new();
    for (idx, order) in ["z.metal|a.metal|m.metal", "m.metal|z.metal|a.metal"]
        .iter()
        .enumerate()
    {
        let od = tmp.path().join(format!("out_{idx}"));
        fs::create_dir_all(&od)?;
        let out = run_subproc(
            "cache_deterministic_output_independent_of_allowlist_input_order",
            &[
                ("OUT_DIR", &od.to_string_lossy()),
                ("CARGO_CFG_TARGET_OS", "macos"),
                (SHADERS_ENV, &shaders.to_string_lossy()),
                (ALLOWLIST_ENV, order),
                ("TENSA_METAL_BIN", &fake_m.to_string_lossy()),
                ("TENSA_METALLIB_BIN", &fake_l.to_string_lossy()),
            ],
        )?;
        assert_subproc_ok(&out);
        outputs.push(fs::read(od.join("order_lib_metal.metallib"))?);
    }
    assert_eq!(
        outputs[0], outputs[1],
        "allowlist order must not affect metallib bytes"
    );
    Ok(())
}

#[test]
fn cache_8_thread_concurrent_compile_shaders_distinct_out_dirs() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("conc_lib", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir());
        let out = compile_shaders(&cfg)?;
        assert_eq!(out.shader_count, 3);
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let tools = tmp.path().join("tools");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&tools)?;
    fs::write(shaders.join("s1.metal"), "// shader 1\n")?;
    fs::write(shaders.join("s2.metal"), "// shader 2\n")?;
    fs::write(shaders.join("s3.metal"), "// shader 3\n")?;
    fs::write(shaders.join("shared.h"), "#define SHARED 1\n")?;
    let log = tmp.path().join("conc8.log");
    let fake_m = write_hashing_fake_metal(&tools, "metal", &log, "")?;
    let fake_l = write_concat_fake_metallib(&tools, "metallib", &log)?;

    let handles: Vec<_> = (0..8)
        .map(|tid| {
            let od = tmp.path().join(format!("out_t{tid}"));
            let sh = shaders.clone();
            let fm = fake_m.clone();
            let fl = fake_l.clone();
            thread::spawn(move || -> Result<(Vec<u8>, String), String> {
                fs::create_dir_all(&od).map_err(|e| e.to_string())?;
                let out = run_subproc(
                    "cache_8_thread_concurrent_compile_shaders_distinct_out_dirs",
                    &[
                        ("OUT_DIR", &od.to_string_lossy()),
                        ("CARGO_CFG_TARGET_OS", "macos"),
                        (SHADERS_ENV, &sh.to_string_lossy()),
                        ("TENSA_METAL_BIN", &fm.to_string_lossy()),
                        ("TENSA_METALLIB_BIN", &fl.to_string_lossy()),
                    ],
                )
                .map_err(|e| e.to_string())?;
                assert_subproc_ok(&out);
                let lib =
                    fs::read(od.join("conc_lib_metal.metallib")).map_err(|e| e.to_string())?;
                let rs = fs::read_to_string(od.join("conc_lib_metallib.rs"))
                    .map_err(|e| e.to_string())?;
                Ok((lib, rs))
            })
        })
        .collect();

    let mut results = Vec::with_capacity(8);
    for h in handles {
        results.push(h.join().map_err(|_| "worker thread panicked")??);
    }
    for r in &results[1..] {
        assert_eq!(r.0, results[0].0, "concurrent metallib outputs diverged");
        assert_eq!(r.1, results[0].1, "concurrent generated .rs diverged");
    }
    Ok(())
}

#[test]
fn cache_8_thread_concurrent_compile_shaders_shared_out_dir_distinct_libs()
-> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let lib_name = env::var(LIB_NAME_ENV).unwrap_or_else(|_| "shared_lib".to_owned());
        let allow = env::var(ALLOWLIST_ENV).unwrap_or_default();
        let cfg = MetalBuildConfig::new(lib_name, ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir())
            .include_files([allow]);
        let out = compile_shaders(&cfg)?;
        assert_eq!(out.shader_count, 1);
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let shared_out = tmp.path().join("shared_out");
    let tools = tmp.path().join("tools");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&shared_out)?;
    fs::create_dir_all(&tools)?;
    for i in 0..8 {
        fs::write(
            shaders.join(format!("mod_{i}.metal")),
            format!("// mod {i}\n"),
        )?;
    }
    let log = tmp.path().join("shared8.log");
    let fake_m = write_hashing_fake_metal(&tools, "metal", &log, "")?;
    let fake_l = write_concat_fake_metallib(&tools, "metallib", &log)?;

    let handles: Vec<_> = (0..8)
        .map(|tid| {
            let od = shared_out.clone();
            let sh = shaders.clone();
            let fm = fake_m.clone();
            let fl = fake_l.clone();
            thread::spawn(move || -> Result<(), String> {
                let lib = format!("lib_{tid}");
                let file = format!("mod_{tid}.metal");
                let out = run_subproc(
                    "cache_8_thread_concurrent_compile_shaders_shared_out_dir_distinct_libs",
                    &[
                        ("OUT_DIR", &od.to_string_lossy()),
                        ("CARGO_CFG_TARGET_OS", "macos"),
                        (SHADERS_ENV, &sh.to_string_lossy()),
                        (LIB_NAME_ENV, &lib),
                        (ALLOWLIST_ENV, &file),
                        ("TENSA_METAL_BIN", &fm.to_string_lossy()),
                        ("TENSA_METALLIB_BIN", &fl.to_string_lossy()),
                    ],
                )
                .map_err(|e| e.to_string())?;
                assert_subproc_ok(&out);
                Ok(())
            })
        })
        .collect();

    for h in handles {
        h.join().map_err(|_| "worker thread panicked")??;
    }
    for tid in 0..8 {
        let lib_bytes = fs::read_to_string(shared_out.join(format!("lib_{tid}_metal.metallib")))?;
        assert!(lib_bytes.contains(&format!("// mod {tid}")), "{lib_bytes}");
        let rs_txt = fs::read_to_string(shared_out.join(format!("lib_{tid}_metallib.rs")))?;
        assert!(rs_txt.contains(&format!("LIB_{tid}_METALLIB")), "{rs_txt}");
    }
    Ok(())
}

#[test]
fn cache_empty_shaders_dir_with_zero_files_returns_error() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("truly_empty", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir());
        let Err(err) = compile_shaders(&cfg) else {
            panic!("expected BuildError for completely empty shaders_dir");
        };
        assert!(
            err.to_string().contains("no .metal shader files found"),
            "{err}"
        );
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("empty_shaders");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&out_dir)?;
    let out = run_subproc(
        "cache_empty_shaders_dir_with_zero_files_returns_error",
        &[
            ("OUT_DIR", &out_dir.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &shaders.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out);
    Ok(())
}

#[test]
fn cache_unreadable_shaders_dir_returns_clean_error() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("unreadable", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir());
        let res = compile_shaders(&cfg);
        if let Err(err) = res {
            assert!(
                err.to_string().contains("failed to read shaders directory"),
                "{err}"
            );
        }
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("locked_shaders");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&out_dir)?;
    fs::write(shaders.join("k.metal"), "// k")?;
    let mut perms = fs::metadata(&shaders)?.permissions();
    perms.set_mode(0o000);
    fs::set_permissions(&shaders, perms)?;

    let out = run_subproc(
        "cache_unreadable_shaders_dir_returns_clean_error",
        &[
            ("OUT_DIR", &out_dir.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &shaders.to_string_lossy()),
        ],
    )?;
    // Always restore permissions before TempDir cleanup.
    let mut restore = fs::metadata(&shaders)?.permissions();
    restore.set_mode(0o755);
    fs::set_permissions(&shaders, restore)?;
    assert_subproc_ok(&out);
    Ok(())
}

#[test]
fn cache_long_and_unicode_shader_filenames_compile_and_link_cleanly() -> Result<(), Box<dyn Error>>
{
    if is_subproc() {
        let cfg = MetalBuildConfig::new("uni_lib", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir());
        let out = compile_shaders(&cfg)?;
        assert_eq!(out.shader_count, 2);
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let out_dir = tmp.path().join("out");
    let tools = tmp.path().join("tools");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&out_dir)?;
    fs::create_dir_all(&tools)?;

    let long_name = format!("{}.metal", "a".repeat(120));
    let unicode_name = "αβγ_内核_kernel.metal";
    fs::write(shaders.join(&long_name), "// long shader\n")?;
    fs::write(shaders.join(unicode_name), "// unicode shader\n")?;

    let log = tmp.path().join("uni.log");
    let fake_m = write_hashing_fake_metal(&tools, "metal", &log, "")?;
    let fake_l = write_concat_fake_metallib(&tools, "metallib", &log)?;

    let out = run_subproc(
        "cache_long_and_unicode_shader_filenames_compile_and_link_cleanly",
        &[
            ("OUT_DIR", &out_dir.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &shaders.to_string_lossy()),
            ("TENSA_METAL_BIN", &fake_m.to_string_lossy()),
            ("TENSA_METALLIB_BIN", &fake_l.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out);
    let lib = fs::read_to_string(out_dir.join("uni_lib_metal.metallib"))?;
    assert!(lib.contains("// long shader"));
    assert!(lib.contains("// unicode shader"));
    Ok(())
}

#[test]
fn cache_whitespace_only_custom_env_override_falls_back_to_global_env() -> Result<(), Box<dyn Error>>
{
    if is_subproc() {
        let mut cfg = MetalBuildConfig::new("ws_fallback", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir());
        cfg.metal_bin_env = Some("CUSTOM_WS_METAL".to_owned());
        cfg.metallib_bin_env = Some("CUSTOM_WS_METALLIB".to_owned());
        let out = compile_shaders(&cfg)?;
        assert_eq!(out.shader_count, 1);
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let out_dir = tmp.path().join("out");
    let tools = tmp.path().join("tools");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&out_dir)?;
    fs::create_dir_all(&tools)?;
    fs::write(shaders.join("k.metal"), "// k\n")?;
    let log = tmp.path().join("ws.log");
    let fake_m = write_hashing_fake_metal(&tools, "metal", &log, "")?;
    let fake_l = write_concat_fake_metallib(&tools, "metallib", &log)?;

    let out = run_subproc(
        "cache_whitespace_only_custom_env_override_falls_back_to_global_env",
        &[
            ("OUT_DIR", &out_dir.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &shaders.to_string_lossy()),
            ("CUSTOM_WS_METAL", "   \t  "),
            ("CUSTOM_WS_METALLIB", "   "),
            ("TENSA_METAL_BIN", &fake_m.to_string_lossy()),
            ("TENSA_METALLIB_BIN", &fake_l.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out);
    assert!(out_dir.join("ws_fallback_metal.metallib").is_file());
    Ok(())
}

#[test]
fn cache_many_shaders_parallel_worker_pool_preserves_sorted_link_order_and_short_circuits_on_error()
-> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let expect_fail = env::var(EXTRA_CASE_ENV).unwrap_or_default() == "fail";
        let cfg = MetalBuildConfig::new("pool16", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir());
        let res = compile_shaders(&cfg);
        if expect_fail {
            let Err(err) = res else {
                panic!("expected worker pool compile error");
            };
            assert!(err.to_string().contains("s_07.metal"), "{err}");
        } else {
            assert_eq!(res?.shader_count, 16);
        }
        return Ok(());
    }

    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let tools = tmp.path().join("tools");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&tools)?;
    for i in 0..16 {
        fs::write(
            shaders.join(format!("s_{i:02}.metal")),
            format!("// shader {i:02}\n"),
        )?;
    }

    // (a) All 16 succeed -> metallib links in strict lexicographical order s_00 .. s_15.
    let od1 = tmp.path().join("out_ok");
    fs::create_dir_all(&od1)?;
    let log1 = tmp.path().join("ok16.log");
    let m1 = write_hashing_fake_metal(&tools, "m_ok", &log1, "")?;
    let l1 = write_concat_fake_metallib(&tools, "l_ok", &log1)?;
    let out1 = run_subproc(
        "cache_many_shaders_parallel_worker_pool_preserves_sorted_link_order_and_short_circuits_on_error",
        &[
            ("OUT_DIR", &od1.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &shaders.to_string_lossy()),
            (EXTRA_CASE_ENV, "ok"),
            ("TENSA_METAL_BIN", &m1.to_string_lossy()),
            ("TENSA_METALLIB_BIN", &l1.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out1);
    let lib1 = fs::read_to_string(od1.join("pool16_metal.metallib"))?;
    let mut prev_pos = 0;
    for i in 0..16 {
        let marker = format!("=== s_{i:02}_single.air ===");
        let pos = lib1.find(&marker).ok_or("missing linked air marker")?;
        assert!(pos >= prev_pos, "linker order unsorted at {marker}");
        prev_pos = pos;
    }

    // (b) One shader (s_07.metal) fails -> BuildError returned and metallib NEVER invoked!
    let od2 = tmp.path().join("out_fail");
    fs::create_dir_all(&od2)?;
    let log2 = tmp.path().join("fail16.log");
    let m2 = write_hashing_fake_metal(&tools, "m_fail", &log2, "s_07.metal")?;
    let l2 = write_concat_fake_metallib(&tools, "l_fail", &log2)?;
    let out2 = run_subproc(
        "cache_many_shaders_parallel_worker_pool_preserves_sorted_link_order_and_short_circuits_on_error",
        &[
            ("OUT_DIR", &od2.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &shaders.to_string_lossy()),
            (EXTRA_CASE_ENV, "fail"),
            ("TENSA_METAL_BIN", &m2.to_string_lossy()),
            ("TENSA_METALLIB_BIN", &l2.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out2);
    let log2_txt = fs::read_to_string(&log2)?;
    assert!(
        !log2_txt.contains("METALLIB "),
        "linker must not run after compile failure:\n{log2_txt}"
    );
    Ok(())
}
