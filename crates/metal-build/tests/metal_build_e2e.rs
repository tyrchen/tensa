//! End-to-end tests for `tensa-metal-build` AOT shader discovery, allowlist filtering, multi-tier
//! macOS/iOS target selection, tool overrides, generated Rust bindings, and error reporting
//! (`clade:VP-50`, Domain D24).
//!
//! Uses subprocess isolation (`current_exe`) with `#![forbid(unsafe_code)]` (no `unsafe`
//! `std::env::set_var`) and POSIX stub compilers so every test is deterministic, parallel-safe,
//! and passes identically on both macOS and GPU-less Linux CI runners.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    env,
    error::Error,
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use tempfile::TempDir;
use tensa_metal_build::{BuildOutput, MetalBuildConfig, ShaderTiers, compile_shaders};

const SUBPROC_ENV: &str = "TENSA_METAL_BUILD_E2E_SUBPROC";
const SHADERS_ENV: &str = "TENSA_METAL_BUILD_E2E_SHADERS";
const EXTRA_INC_ENV: &str = "TENSA_METAL_BUILD_E2E_EXTRA_INC";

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

/// Writes a POSIX fake `metal` compiler script that logs every invocation, supports `-E` flag
/// probing against `accept_stds` (space-separated list, or `"ALL"`), and creates `.air` outputs
/// when `-o <path>` is passed unless `fail_on_compile` is set.
fn write_fake_metal(
    dir: &Path,
    name: &str,
    log_path: &Path,
    accept_stds: &str,
    fail_on_compile: bool,
) -> Result<PathBuf, Box<dyn Error>> {
    let path = dir.join(name);
    let fail_code = if fail_on_compile { "1" } else { "0" };
    let script = format!(
        "#!/bin/sh\necho \"METAL $@\" >> \
         \"{log}\"\nACCEPT=\"{accept}\"\nIS_PROBE=0\nSTD_FLAG=\"\"\nOUT_FILE=\"\"\nPREV=\"\"\nfor \
         arg in \"$@\"; do\nif [ \"$PREV\" = \"-o\" ]; \
         then\nOUT_FILE=\"$arg\"\nPREV=\"\"\ncontinue\nfi\ncase \"$arg\" in\n-E) IS_PROBE=1 \
         ;;\n-std=*) STD_FLAG=\"$arg\" ;;\n-o) PREV=\"-o\" ;;\nesac\ndone\nif [ \"$IS_PROBE\" = \
         \"1\" ]; then\nif [ \"$ACCEPT\" = \"ALL\" ]; then\nexit 0\nfi\nfor ok in $ACCEPT; do\nif \
         [ \"$STD_FLAG\" = \"$ok\" ]; then\nexit 0\nfi\ndone\nexit 1\nfi\nif [ \"{fail}\" = \"1\" \
         ]; then\nexit 1\nfi\nif [ -n \"$OUT_FILE\" ]; then\nprintf 'AIR:%s\\n' \"$STD_FLAG\" > \
         \"$OUT_FILE\"\nfi\nexit 0\n",
        log = log_path.display(),
        accept = accept_stds,
        fail = fail_code,
    );
    write_executable(&path, &script)?;
    Ok(path)
}

/// Writes a POSIX fake `metallib` linker script that logs every invocation and writes a dummy
/// `.metallib` file at `-o <path>` unless `fail_on_link` is set.
fn write_fake_metallib(
    dir: &Path,
    name: &str,
    log_path: &Path,
    fail_on_link: bool,
) -> Result<PathBuf, Box<dyn Error>> {
    let path = dir.join(name);
    let fail_code = if fail_on_link { "1" } else { "0" };
    let script = format!(
        "#!/bin/sh\necho \"METALLIB $@\" >> \"{log}\"\nif [ \"{fail}\" = \"1\" ]; then\nexit \
         1\nfi\nOUT_FILE=\"\"\nPREV=\"\"\nfor arg in \"$@\"; do\nif [ \"$PREV\" = \"-o\" ]; \
         then\nOUT_FILE=\"$arg\"\nPREV=\"\"\ncontinue\nfi\nif [ \"$arg\" = \"-o\" ]; \
         then\nPREV=\"-o\"\nfi\ndone\nif [ -n \"$OUT_FILE\" ]; then\nprintf 'MTLB-FAKE' > \
         \"$OUT_FILE\"\nfi\nexit 0\n",
        log = log_path.display(),
        fail = fail_code,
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

fn make_shader_fixture(dir: &Path, files: &[(&str, &str)]) -> Result<(), Box<dyn Error>> {
    for &(name, content) in files {
        fs::write(dir.join(name), content)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 20 strictly orthogonal tests
// ---------------------------------------------------------------------------

#[test]
fn config_builder_defaults_const_name_hyphen_normalization_and_overrides() {
    let cfg = MetalBuildConfig::new("my-model-v2", ShaderTiers::Metal3And4);
    assert_eq!(cfg.library_name, "my-model-v2");
    assert_eq!(cfg.const_name, "MY_MODEL_V2_METALLIB");
    assert_eq!(cfg.tiers, ShaderTiers::Metal3And4);
    assert!(cfg.include_files.is_none());
    assert!(cfg.extra_include_dirs.is_empty());
    assert!(cfg.metal_bin_env.is_none());
    assert!(cfg.metallib_bin_env.is_none());
    assert!(cfg.shaders_dir.ends_with("shaders"));

    let custom = cfg
        .shaders_dir("/tmp/custom_shaders")
        .include_files(["a.metal", "b.metal"])
        .include_dir("/tmp/inc1")
        .include_dir("/tmp/inc2")
        .const_name("CUSTOM_LIB");
    assert_eq!(custom.shaders_dir, PathBuf::from("/tmp/custom_shaders"));
    assert_eq!(
        custom.include_files,
        Some(vec!["a.metal".to_owned(), "b.metal".to_owned()])
    );
    assert_eq!(
        custom.extra_include_dirs,
        vec![PathBuf::from("/tmp/inc1"), PathBuf::from("/tmp/inc2")]
    );
    assert_eq!(custom.const_name, "CUSTOM_LIB");
}

#[test]
fn shader_tiers_enum_traits_and_distinct_variants() {
    let all = [
        ShaderTiers::LatestSingle,
        ShaderTiers::Metal3And4,
        ShaderTiers::Metal2And3And4,
    ];
    for (i, a) in all.iter().enumerate() {
        let copied: ShaderTiers = *a;
        assert_eq!(copied, *a);
        assert!(!format!("{a:?}").is_empty());
        for (j, b) in all.iter().enumerate() {
            assert_eq!(a == b, i == j);
        }
    }
}

#[test]
fn compile_shaders_fails_when_out_dir_unset() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("no_out", ShaderTiers::LatestSingle);
        let Err(err) = compile_shaders(&cfg) else {
            panic!("expected BuildError when OUT_DIR is unset");
        };
        let msg = err.to_string();
        assert!(msg.contains("OUT_DIR is not set"), "{msg}");
        let dyn_err: &dyn Error = &err;
        assert!(dyn_err.source().is_none());
        return Ok(());
    }
    let out = run_subproc(
        "compile_shaders_fails_when_out_dir_unset",
        &[("CARGO_CFG_TARGET_OS", "macos")],
    )?;
    assert_subproc_ok(&out);
    Ok(())
}

#[test]
fn compile_shaders_non_apple_linux_emits_stub_with_zero_shaders() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("linux_lib", ShaderTiers::Metal2And3And4)
            .shaders_dir("/nonexistent/should/not/be/read");
        let output: BuildOutput = compile_shaders(&cfg)?;
        assert_eq!(output.shader_count, 0);
        assert!(!output.has_metal2);
        assert!(!output.has_metal4);
        assert!(!output.has_metal41);
        assert!(output.generated_rs.ends_with("linux_lib_metallib.rs"));
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let out_dir = tmp.path().to_string_lossy().into_owned();
    let out = run_subproc(
        "compile_shaders_non_apple_linux_emits_stub_with_zero_shaders",
        &[("OUT_DIR", &out_dir), ("CARGO_CFG_TARGET_OS", "linux")],
    )?;
    assert_subproc_ok(&out);
    let stub = fs::read_to_string(tmp.path().join("linux_lib_metallib.rs"))?;
    assert!(stub.contains("macOS or iOS"), "{stub}");
    Ok(())
}

#[test]
fn compile_shaders_non_apple_windows_and_empty_os_emit_stub() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("win_lib", ShaderTiers::Metal3And4);
        let output = compile_shaders(&cfg)?;
        assert_eq!(output.shader_count, 0);
        assert!(!output.has_metal4);
        return Ok(());
    }
    for os in ["windows", ""] {
        let tmp = TempDir::new()?;
        let out_dir = tmp.path().to_string_lossy().into_owned();
        let out = run_subproc(
            "compile_shaders_non_apple_windows_and_empty_os_emit_stub",
            &[("OUT_DIR", &out_dir), ("CARGO_CFG_TARGET_OS", os)],
        )?;
        assert_subproc_ok(&out);
        assert!(tmp.path().join("win_lib_metallib.rs").is_file());
    }
    Ok(())
}

#[test]
fn compile_shaders_missing_shaders_dir_returns_error() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("missing_dir", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir());
        let Err(err) = compile_shaders(&cfg) else {
            panic!("expected BuildError for missing shaders_dir");
        };
        assert!(
            err.to_string().contains("failed to read shaders directory"),
            "{err}"
        );
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let missing = tmp.path().join("does_not_exist");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&out_dir)?;
    let out = run_subproc(
        "compile_shaders_missing_shaders_dir_returns_error",
        &[
            ("OUT_DIR", &out_dir.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &missing.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out);
    Ok(())
}

#[test]
fn compile_shaders_empty_shaders_dir_with_only_headers_returns_error() -> Result<(), Box<dyn Error>>
{
    if is_subproc() {
        let cfg = MetalBuildConfig::new("empty_dir", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir());
        let Err(err) = compile_shaders(&cfg) else {
            panic!("expected BuildError when no .metal files exist");
        };
        assert!(
            err.to_string().contains("no .metal shader files found"),
            "{err}"
        );
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&out_dir)?;
    make_shader_fixture(&shaders, &[("common.h", "// header"), ("README.txt", "hi")])?;

    let out = run_subproc(
        "compile_shaders_empty_shaders_dir_with_only_headers_returns_error",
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
fn compile_shaders_empty_allowlist_returns_error() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("empty_allow", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir())
            .include_files(Vec::<String>::new());
        let Err(err) = compile_shaders(&cfg) else {
            panic!("expected BuildError for empty allowlist");
        };
        assert!(
            err.to_string().contains("no .metal shader files found"),
            "{err}"
        );
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&out_dir)?;
    make_shader_fixture(&shaders, &[("a.metal", "// a")])?;

    let out = run_subproc(
        "compile_shaders_empty_allowlist_returns_error",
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
fn compile_shaders_allowlist_missing_file_returns_error() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("missing_allow", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir())
            .include_files(["a.metal", "ghost.metal"]);
        let Err(err) = compile_shaders(&cfg) else {
            panic!("expected BuildError for missing allowlisted file");
        };
        let msg = err.to_string();
        assert!(
            msg.contains("ghost.metal") && msg.contains("not found"),
            "{msg}"
        );
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&out_dir)?;
    make_shader_fixture(&shaders, &[("a.metal", "// a")])?;

    let out = run_subproc(
        "compile_shaders_allowlist_missing_file_returns_error",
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
fn compile_shaders_allowlist_non_metal_extension_returns_error() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("bad_ext", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir())
            .include_files(["common.h"]);
        let Err(err) = compile_shaders(&cfg) else {
            panic!("expected BuildError for non-.metal allowlist entry");
        };
        let msg = err.to_string();
        assert!(msg.contains("common.h") && msg.contains(".metal"), "{msg}");
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&out_dir)?;
    make_shader_fixture(&shaders, &[("a.metal", "// a"), ("common.h", "// h")])?;

    let out = run_subproc(
        "compile_shaders_allowlist_non_metal_extension_returns_error",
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
fn compile_shaders_allowlist_filters_subset_and_deduplicates_entries() -> Result<(), Box<dyn Error>>
{
    if is_subproc() {
        let cfg = MetalBuildConfig::new("subset_lib", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir())
            .include_files(["b.metal", "b.metal", "a.metal"]);
        let output = compile_shaders(&cfg)?;
        assert_eq!(output.shader_count, 2);
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let out_dir = tmp.path().join("out");
    let tools = tmp.path().join("tools");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&out_dir)?;
    fs::create_dir_all(&tools)?;
    make_shader_fixture(
        &shaders,
        &[
            ("a.metal", "// a"),
            ("b.metal", "// b"),
            ("excluded.metal", "// excluded"),
            ("shared.h", "// h"),
        ],
    )?;
    let log_path = tmp.path().join("invocations.log");
    let fake_metal = write_fake_metal(&tools, "metal", &log_path, "-std=metal3.2", false)?;
    let fake_lib = write_fake_metallib(&tools, "metallib", &log_path, false)?;

    let out = run_subproc(
        "compile_shaders_allowlist_filters_subset_and_deduplicates_entries",
        &[
            ("OUT_DIR", &out_dir.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &shaders.to_string_lossy()),
            ("TENSA_METAL_BIN", &fake_metal.to_string_lossy()),
            ("TENSA_METALLIB_BIN", &fake_lib.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out);

    let log = fs::read_to_string(&log_path)?;
    assert!(log.contains("a.metal"), "{log}");
    assert!(log.contains("b.metal"), "{log}");
    assert!(!log.contains("excluded.metal"), "{log}");
    // Deduplication: b.metal should appear in exactly one compile invocation.
    let b_compiles = log
        .lines()
        .filter(|l| l.starts_with("METAL ") && l.contains("b.metal"))
        .count();
    assert_eq!(b_compiles, 1, "{log}");

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("shared.h"), "{stdout}");
    let dir_rerun = format!("cargo:rerun-if-changed={}\n", shaders.display());
    assert!(
        !stdout.contains(&dir_rerun),
        "allowlist must not watch entire dir: {stdout}"
    );
    Ok(())
}

#[test]
fn compile_shaders_no_allowlist_compiles_all_and_passes_extra_include_dir()
-> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let extra = PathBuf::from(env::var_os(EXTRA_INC_ENV).unwrap_or_default());
        let cfg = MetalBuildConfig::new("all_lib", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir())
            .include_dir(extra);
        let output = compile_shaders(&cfg)?;
        assert_eq!(output.shader_count, 3);
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let extra_inc = tmp.path().join("extra_inc");
    let out_dir = tmp.path().join("out");
    let tools = tmp.path().join("tools");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&extra_inc)?;
    fs::create_dir_all(&out_dir)?;
    fs::create_dir_all(&tools)?;
    make_shader_fixture(
        &shaders,
        &[
            ("z.metal", "// z"),
            ("a.metal", "// a"),
            ("m.metal", "// m"),
            ("defs.h", "// defs"),
        ],
    )?;
    let log_path = tmp.path().join("invocations.log");
    let fake_metal = write_fake_metal(&tools, "metal", &log_path, "-std=metal3.2", false)?;
    let fake_lib = write_fake_metallib(&tools, "metallib", &log_path, false)?;

    let out = run_subproc(
        "compile_shaders_no_allowlist_compiles_all_and_passes_extra_include_dir",
        &[
            ("OUT_DIR", &out_dir.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &shaders.to_string_lossy()),
            (EXTRA_INC_ENV, &extra_inc.to_string_lossy()),
            ("TENSA_METAL_BIN", &fake_metal.to_string_lossy()),
            ("TENSA_METALLIB_BIN", &fake_lib.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out);

    let log = fs::read_to_string(&log_path)?;
    assert!(log.contains("a.metal") && log.contains("m.metal") && log.contains("z.metal"));
    assert!(
        log.contains(&format!("-I {}", extra_inc.display())),
        "{log}"
    );
    assert!(log.contains("-fmodules-cache-path="), "{log}");

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains(&format!("cargo:rerun-if-changed={}", shaders.display())),
        "{stdout}"
    );
    assert!(stdout.contains("tensa_bf16_compat.h"), "{stdout}");
    Ok(())
}

#[test]
fn compile_shaders_ios_device_uses_metal31_and_ios17_min_os() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("ios_dev", ShaderTiers::Metal2And3And4)
            .shaders_dir(subproc_shaders_dir());
        let output = compile_shaders(&cfg)?;
        assert_eq!(output.shader_count, 1);
        assert!(!output.has_metal2);
        assert!(!output.has_metal4);
        assert!(!output.has_metal41);
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let out_dir = tmp.path().join("out");
    let tools = tmp.path().join("tools");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&out_dir)?;
    fs::create_dir_all(&tools)?;
    make_shader_fixture(&shaders, &[("kernel.metal", "// k")])?;
    let log_path = tmp.path().join("invocations.log");
    let fake_metal = write_fake_metal(&tools, "metal", &log_path, "ALL", false)?;
    let fake_lib = write_fake_metallib(&tools, "metallib", &log_path, false)?;

    let out = run_subproc(
        "compile_shaders_ios_device_uses_metal31_and_ios17_min_os",
        &[
            ("OUT_DIR", &out_dir.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "ios"),
            ("CARGO_CFG_TARGET_ABI", ""),
            (SHADERS_ENV, &shaders.to_string_lossy()),
            ("TENSA_METAL_BIN", &fake_metal.to_string_lossy()),
            ("TENSA_METALLIB_BIN", &fake_lib.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out);

    let log = fs::read_to_string(&log_path)?;
    assert!(log.contains("-std=metal3.1"), "{log}");
    assert!(log.contains("-mios-version-min=17.0"), "{log}");
    assert!(log.contains("-O2 -ffast-math"), "{log}");
    assert!(out_dir.join("ios_dev_metal3.metallib").is_file());

    let generated = fs::read_to_string(out_dir.join("ios_dev_metallib.rs"))?;
    assert!(generated.contains("pub const IOS_DEV_METALLIB: ::tensa_core::TieredMetallib"));
    assert!(generated.contains("metal2: None"));
    assert!(generated.contains("ios_dev_metal3.metallib"));
    assert!(generated.contains("metal4: None"));
    assert!(generated.contains("metal41: None"));
    Ok(())
}

#[test]
fn compile_shaders_ios_simulator_uses_metal31_and_sim17_min_os() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("ios_sim", ShaderTiers::Metal3And4)
            .shaders_dir(subproc_shaders_dir());
        let output = compile_shaders(&cfg)?;
        assert_eq!(output.shader_count, 1);
        assert!(!output.has_metal4);
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let out_dir = tmp.path().join("out");
    let tools = tmp.path().join("tools");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&out_dir)?;
    fs::create_dir_all(&tools)?;
    make_shader_fixture(&shaders, &[("kernel.metal", "// k")])?;
    let log_path = tmp.path().join("invocations.log");
    let fake_metal = write_fake_metal(&tools, "metal", &log_path, "ALL", false)?;
    let fake_lib = write_fake_metallib(&tools, "metallib", &log_path, false)?;

    let out = run_subproc(
        "compile_shaders_ios_simulator_uses_metal31_and_sim17_min_os",
        &[
            ("OUT_DIR", &out_dir.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "ios"),
            ("CARGO_CFG_TARGET_ABI", "sim"),
            (SHADERS_ENV, &shaders.to_string_lossy()),
            ("TENSA_METAL_BIN", &fake_metal.to_string_lossy()),
            ("TENSA_METALLIB_BIN", &fake_lib.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out);

    let log = fs::read_to_string(&log_path)?;
    assert!(log.contains("-std=metal3.1"), "{log}");
    assert!(log.contains("-miphonesimulator-version-min=17.0"), "{log}");
    assert!(out_dir.join("ios_sim_metal3.metallib").is_file());
    Ok(())
}

#[test]
fn compile_shaders_macos_latest_single_respects_no_41_and_falls_back_to_32()
-> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("single_lib", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir());
        let output = compile_shaders(&cfg)?;
        assert_eq!(output.shader_count, 1);
        assert!(!output.has_metal4);
        assert!(!output.has_metal41);
        return Ok(());
    }

    // Case 1: TENSA_METAL_NO_41=1 skips metal4.1 probe and selects metal4.0.
    let tmp1 = TempDir::new()?;
    let s1 = tmp1.path().join("shaders");
    let o1 = tmp1.path().join("out");
    let t1 = tmp1.path().join("tools");
    fs::create_dir_all(&s1)?;
    fs::create_dir_all(&o1)?;
    fs::create_dir_all(&t1)?;
    make_shader_fixture(&s1, &[("k.metal", "// k")])?;
    let log1 = tmp1.path().join("log1.txt");
    let m1 = write_fake_metal(&t1, "metal", &log1, "ALL", false)?;
    let l1 = write_fake_metallib(&t1, "metallib", &log1, false)?;
    let out1 = run_subproc(
        "compile_shaders_macos_latest_single_respects_no_41_and_falls_back_to_32",
        &[
            ("OUT_DIR", &o1.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            ("TENSA_METAL_NO_41", "1"),
            (SHADERS_ENV, &s1.to_string_lossy()),
            ("TENSA_METAL_BIN", &m1.to_string_lossy()),
            ("TENSA_METALLIB_BIN", &l1.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out1);
    let log1_txt = fs::read_to_string(&log1)?;
    assert!(!log1_txt.contains("-std=metal4.1"), "{log1_txt}");
    assert!(log1_txt.contains("-std=metal4.0"), "{log1_txt}");
    assert!(o1.join("single_lib_metal.metallib").is_file());

    // Case 2: Compiler only supports metal3.2 -> falls back from 4.1 -> 4.0 -> 3.2.
    let tmp2 = TempDir::new()?;
    let s2 = tmp2.path().join("shaders");
    let o2 = tmp2.path().join("out");
    let t2 = tmp2.path().join("tools");
    fs::create_dir_all(&s2)?;
    fs::create_dir_all(&o2)?;
    fs::create_dir_all(&t2)?;
    make_shader_fixture(&s2, &[("k.metal", "// k")])?;
    let log2 = tmp2.path().join("log2.txt");
    let m2 = write_fake_metal(&t2, "metal", &log2, "-std=metal3.2", false)?;
    let l2 = write_fake_metallib(&t2, "metallib", &log2, false)?;
    let out2 = run_subproc(
        "compile_shaders_macos_latest_single_respects_no_41_and_falls_back_to_32",
        &[
            ("OUT_DIR", &o2.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &s2.to_string_lossy()),
            ("TENSA_METAL_BIN", &m2.to_string_lossy()),
            ("TENSA_METALLIB_BIN", &l2.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out2);
    let log2_txt = fs::read_to_string(&log2)?;
    assert!(log2_txt.contains("-std=metal3.2"), "{log2_txt}");
    Ok(())
}

#[test]
fn compile_shaders_macos_metal3_and_4_generates_tiered_rust_bundle() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("qwen4", ShaderTiers::Metal3And4)
            .shaders_dir(subproc_shaders_dir())
            .const_name("QWEN4_CUSTOM_METALLIB");
        let output = compile_shaders(&cfg)?;
        assert_eq!(output.shader_count, 1);
        assert!(!output.has_metal2);
        assert!(output.has_metal4);
        assert!(output.has_metal41);
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let out_dir = tmp.path().join("out");
    let tools = tmp.path().join("tools");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&out_dir)?;
    fs::create_dir_all(&tools)?;
    make_shader_fixture(&shaders, &[("gemm.metal", "// gemm")])?;
    let log_path = tmp.path().join("invocations.log");
    let fake_metal = write_fake_metal(
        &tools,
        "metal",
        &log_path,
        "-std=metal3.1 -std=metal4.0 -std=metal4.1",
        false,
    )?;
    let fake_lib = write_fake_metallib(&tools, "metallib", &log_path, false)?;

    let out = run_subproc(
        "compile_shaders_macos_metal3_and_4_generates_tiered_rust_bundle",
        &[
            ("OUT_DIR", &out_dir.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &shaders.to_string_lossy()),
            ("TENSA_METAL_BIN", &fake_metal.to_string_lossy()),
            ("TENSA_METALLIB_BIN", &fake_lib.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out);

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("cargo:rustc-cfg=has_metal4_metallib"),
        "{stdout}"
    );
    assert!(
        stdout.contains("cargo:rustc-cfg=has_metal41_metallib"),
        "{stdout}"
    );
    assert!(
        !stdout.contains("cargo:rustc-cfg=has_metal2_metallib"),
        "{stdout}"
    );

    let log = fs::read_to_string(&log_path)?;
    assert!(log.contains("-mmacos-version-min=14.0"), "{log}");
    assert!(log.contains("-mmacos-version-min=26.0"), "{log}");
    assert!(log.contains("-mmacos-version-min=27.0"), "{log}");

    let generated = fs::read_to_string(out_dir.join("qwen4_metallib.rs"))?;
    assert!(generated.contains("pub const QWEN4_CUSTOM_METALLIB: ::tensa_core::TieredMetallib"));
    assert!(generated.contains("name: \"qwen4\""));
    assert!(generated.contains("metal2: None"));
    assert!(generated.contains("qwen4_metal3.metallib"));
    assert!(generated.contains("qwen4_metal4.metallib"));
    assert!(generated.contains("qwen4_metal41.metallib"));
    Ok(())
}

#[test]
fn compile_shaders_macos_metal2_3_4_uses_metal30_fallback_when_metal24_unavailable()
-> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let cfg = MetalBuildConfig::new("compat", ShaderTiers::Metal2And3And4)
            .shaders_dir(subproc_shaders_dir());
        let output = compile_shaders(&cfg)?;
        assert_eq!(output.shader_count, 1);
        assert!(output.has_metal2);
        assert!(!output.has_metal4);
        assert!(!output.has_metal41);
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let out_dir = tmp.path().join("out");
    let tools = tmp.path().join("tools");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&out_dir)?;
    fs::create_dir_all(&tools)?;
    make_shader_fixture(&shaders, &[("k.metal", "// k")])?;
    let log_path = tmp.path().join("invocations.log");
    // Reject macos-metal2.4, metal3.1, metal4.0, metal4.1 -> forces metal3.0 (13.0) + metal3.2
    // (15.0)
    let fake_metal = write_fake_metal(&tools, "metal", &log_path, "-std=metal3.2", false)?;
    let fake_lib = write_fake_metallib(&tools, "metallib", &log_path, false)?;

    let out = run_subproc(
        "compile_shaders_macos_metal2_3_4_uses_metal30_fallback_when_metal24_unavailable",
        &[
            ("OUT_DIR", &out_dir.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &shaders.to_string_lossy()),
            ("TENSA_METAL_BIN", &fake_metal.to_string_lossy()),
            ("TENSA_METALLIB_BIN", &fake_lib.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out);

    let log = fs::read_to_string(&log_path)?;
    assert!(
        log.contains("-std=metal3.0 -mmacos-version-min=13.0"),
        "{log}"
    );
    assert!(
        log.contains("-std=metal3.2 -mmacos-version-min=15.0"),
        "{log}"
    );

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("cargo:rustc-cfg=has_metal2_metallib"),
        "{stdout}"
    );
    assert!(out_dir.join("compat_metal2.metallib").is_file());
    assert!(out_dir.join("compat_metal3.metallib").is_file());
    Ok(())
}

#[test]
fn compile_shaders_custom_crate_tool_env_overrides_global_env() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let mut cfg = MetalBuildConfig::new("override_lib", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir());
        cfg.metal_bin_env = Some("MY_CRATE_METAL_BIN".to_owned());
        cfg.metallib_bin_env = Some("MY_CRATE_METALLIB_BIN".to_owned());
        let output = compile_shaders(&cfg)?;
        assert_eq!(output.shader_count, 1);
        return Ok(());
    }
    let tmp = TempDir::new()?;
    let shaders = tmp.path().join("shaders");
    let out_dir = tmp.path().join("out");
    let tools = tmp.path().join("tools");
    fs::create_dir_all(&shaders)?;
    fs::create_dir_all(&out_dir)?;
    fs::create_dir_all(&tools)?;
    make_shader_fixture(&shaders, &[("k.metal", "// k")])?;
    let log_path = tmp.path().join("invocations.log");
    let fake_metal = write_fake_metal(&tools, "custom_metal", &log_path, "-std=metal3.2", false)?;
    let fake_lib = write_fake_metallib(&tools, "custom_metallib", &log_path, false)?;

    let out = run_subproc(
        "compile_shaders_custom_crate_tool_env_overrides_global_env",
        &[
            ("OUT_DIR", &out_dir.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &shaders.to_string_lossy()),
            // Poison global overrides to prove crate-specific overrides take precedence.
            ("TENSA_METAL_BIN", "/nonexistent/broken_metal"),
            ("TENSA_METALLIB_BIN", "/nonexistent/broken_metallib"),
            ("MY_CRATE_METAL_BIN", &fake_metal.to_string_lossy()),
            ("MY_CRATE_METALLIB_BIN", &fake_lib.to_string_lossy()),
        ],
    )?;
    assert_subproc_ok(&out);

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("cargo:rerun-if-env-changed=MY_CRATE_METAL_BIN"),
        "{stdout}"
    );
    assert!(
        stdout.contains("cargo:rerun-if-env-changed=MY_CRATE_METALLIB_BIN"),
        "{stdout}"
    );
    Ok(())
}

#[test]
fn compile_shaders_propagates_compiler_and_linker_failures() -> Result<(), Box<dyn Error>> {
    if is_subproc() {
        let expect_stage = env::var("TENSA_EXPECT_FAIL_STAGE").unwrap_or_default();
        let cfg = MetalBuildConfig::new("fail_lib", ShaderTiers::LatestSingle)
            .shaders_dir(subproc_shaders_dir());
        let Err(err) = compile_shaders(&cfg) else {
            panic!("expected BuildError for {expect_stage}");
        };
        let msg = err.to_string();
        assert!(
            msg.contains(&expect_stage),
            "expected '{expect_stage}' in '{msg}'"
        );
        return Ok(());
    }

    // (a) Compiler exits non-zero
    let tmp1 = TempDir::new()?;
    let s1 = tmp1.path().join("shaders");
    let o1 = tmp1.path().join("out");
    let t1 = tmp1.path().join("tools");
    fs::create_dir_all(&s1)?;
    fs::create_dir_all(&o1)?;
    fs::create_dir_all(&t1)?;
    make_shader_fixture(&s1, &[("broken.metal", "syntax error")])?;
    let log1 = tmp1.path().join("log1.txt");
    let m1 = write_fake_metal(&t1, "metal", &log1, "-std=metal3.2", true)?;
    let l1 = write_fake_metallib(&t1, "metallib", &log1, false)?;
    let out1 = run_subproc(
        "compile_shaders_propagates_compiler_and_linker_failures",
        &[
            ("OUT_DIR", &o1.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &s1.to_string_lossy()),
            ("TENSA_METAL_BIN", &m1.to_string_lossy()),
            ("TENSA_METALLIB_BIN", &l1.to_string_lossy()),
            ("TENSA_EXPECT_FAIL_STAGE", "broken.metal"),
        ],
    )?;
    assert_subproc_ok(&out1);

    // (b) Linker (`metallib`) exits non-zero
    let tmp2 = TempDir::new()?;
    let s2 = tmp2.path().join("shaders");
    let o2 = tmp2.path().join("out");
    let t2 = tmp2.path().join("tools");
    fs::create_dir_all(&s2)?;
    fs::create_dir_all(&o2)?;
    fs::create_dir_all(&t2)?;
    make_shader_fixture(&s2, &[("ok.metal", "// ok")])?;
    let log2 = tmp2.path().join("log2.txt");
    let m2 = write_fake_metal(&t2, "metal", &log2, "-std=metal3.2", false)?;
    let l2 = write_fake_metallib(&t2, "metallib", &log2, true)?;
    let out2 = run_subproc(
        "compile_shaders_propagates_compiler_and_linker_failures",
        &[
            ("OUT_DIR", &o2.to_string_lossy()),
            ("CARGO_CFG_TARGET_OS", "macos"),
            (SHADERS_ENV, &s2.to_string_lossy()),
            ("TENSA_METAL_BIN", &m2.to_string_lossy()),
            ("TENSA_METALLIB_BIN", &l2.to_string_lossy()),
            ("TENSA_EXPECT_FAIL_STAGE", "metallib"),
        ],
    )?;
    assert_subproc_ok(&out2);
    Ok(())
}

#[test]
fn shared_bf16_compat_header_contract_and_real_macos_aot_smoke() -> Result<(), Box<dyn Error>> {
    let header_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("include")
        .join("tensa_bf16_compat.h");
    let header_src = fs::read_to_string(&header_path)?;
    assert!(header_src.contains("bf16_to_f32"));
    assert!(header_src.contains("f32_to_bf16"));
    assert!(header_src.contains("__METAL_VERSION__ >= 310"));

    #[cfg(target_os = "macos")]
    {
        if is_subproc() {
            let cfg = MetalBuildConfig::new("real_smoke", ShaderTiers::LatestSingle)
                .shaders_dir(subproc_shaders_dir());
            let output = compile_shaders(&cfg)?;
            assert_eq!(output.shader_count, 1);
            return Ok(());
        }
        let has_metal = Command::new("xcrun")
            .args(["--find", "metal"])
            .output()
            .is_ok_and(|o| o.status.success());
        if has_metal {
            let tmp = TempDir::new()?;
            let shaders = tmp.path().join("shaders");
            let out_dir = tmp.path().join("out");
            fs::create_dir_all(&shaders)?;
            fs::create_dir_all(&out_dir)?;
            make_shader_fixture(
                &shaders,
                &[(
                    "bf16_smoke.metal",
                    "#include \"tensa_bf16_compat.h\"\nkernel void bf16_id(device const bf16_t* x \
                     [[buffer(0)]], device float* y [[buffer(1)]], uint gid \
                     [[thread_position_in_grid]]) {\ny[gid] = bf16_to_f32(x[gid]);\n}\n",
                )],
            )?;
            let out = run_subproc(
                "shared_bf16_compat_header_contract_and_real_macos_aot_smoke",
                &[
                    ("OUT_DIR", &out_dir.to_string_lossy()),
                    ("CARGO_CFG_TARGET_OS", "macos"),
                    (SHADERS_ENV, &shaders.to_string_lossy()),
                ],
            )?;
            assert_subproc_ok(&out);
            let metallib_bytes = fs::read(out_dir.join("real_smoke_metal.metallib"))?;
            assert!(
                metallib_bytes.starts_with(b"MTLB"),
                "expected real Metal binary magic MTLB"
            );
        }
    }
    Ok(())
}
