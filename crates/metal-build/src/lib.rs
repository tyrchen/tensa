//! Zero-dependency build-script helper for AOT-compiling Apple Metal compute shaders (`.metal`)
//! into embedded `.metallib` binaries (`clade:RFC-109`, `clade:RES-188`).
//!
//! Features:
//! - Single-tier (Metal 4.0 / 3.2), two-tier (Metal 3 + optional Metal 4 NAX), and three-tier
//!   (Metal 2.4 + Metal 3 + optional Metal 4 NAX) AOT builds with explicit `-mmacos-version-min`
//!   deployment targets.
//! - Sandboxed `-fmodules-cache-path` inside `OUT_DIR/metal-module-cache`.
//! - Custom compiler overrides via `TENSA_METAL_BIN` / `TENSA_METALLIB_BIN` (plus optional
//!   crate-specific overrides).
//! - Generates a ready-to-`include!` Rust snippet defining a `tensa_core::TieredMetallib` constant.
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::print_stdout
)]

use std::{
    env,
    ffi::OsStr,
    fmt, fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
};

/// Which AOT Metal language tiers to compile for a shader directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderTiers {
    /// Compile one library using `-std=metal4.0` when the host SDK supports it, falling back to
    /// `-std=metal3.2`.
    LatestSingle,
    /// Always compile portable Metal 3.1/3.2 (`macOS 14.0+`) plus optional Metal 4.0 NAX
    /// (`macOS 26.0+`).
    Metal3And4,
    /// Compile Metal 2.4 (`macOS 12.0+`), portable Metal 3.1/3.2 (`macOS 14.0+`), and optional
    /// Metal 4.0 NAX (`macOS 26.0+`).
    Metal2And3And4,
}

/// Configuration for compiling a crate's Metal shader directory inside `build.rs`.
#[derive(Debug, Clone)]
pub struct MetalBuildConfig {
    /// Logical library name used for `.metallib` filenames and diagnostics (e.g. `"qwen4"`).
    pub library_name: String,
    /// Path to the directory containing `.metal` and `.h` shader sources.
    pub shaders_dir: PathBuf,
    /// Additional `-I` include directories exposed to the Metal compiler.
    pub extra_include_dirs: Vec<PathBuf>,
    /// Target AOT compilation tiers.
    pub tiers: ShaderTiers,
    /// Optional crate-specific env var checked before `TENSA_METAL_BIN`.
    pub metal_bin_env: Option<String>,
    /// Optional crate-specific env var checked before `TENSA_METALLIB_BIN`.
    pub metallib_bin_env: Option<String>,
    /// Name of the generated `TieredMetallib` Rust constant (e.g. `"QWEN4_METALLIB"`).
    pub const_name: String,
}

/// Result returned by [`compile_shaders`] describing the generated `.metallib` artifacts.
#[derive(Debug, Clone)]
pub struct BuildOutput {
    /// Path to the generated Rust source file exporting `TieredMetallib` (inside `OUT_DIR`).
    pub generated_rs: PathBuf,
    /// Whether a Metal 2.4 compatibility `.metallib` was compiled.
    pub has_metal2: bool,
    /// Whether a Metal 4.0 `.metallib` was compiled.
    pub has_metal4: bool,
    /// Whether a Metal 4.1 `.metallib` was compiled (`macOS 27.0+`).
    pub has_metal41: bool,
    /// Number of `.metal` shader files compiled.
    pub shader_count: usize,
}

/// Error returned when shader discovery, compilation, or linking fails.
#[derive(Debug)]
pub struct BuildError(String);

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BuildError {}

impl MetalBuildConfig {
    /// Creates a build config for `library_name` with shaders located under
    /// `<CARGO_MANIFEST_DIR>/shaders`.
    #[must_use]
    pub fn new(library_name: impl Into<String>, tiers: ShaderTiers) -> Self {
        let name = library_name.into();
        let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
        let const_name = format!("{}_METALLIB", name.to_ascii_uppercase().replace('-', "_"));
        Self {
            library_name: name,
            shaders_dir: manifest_dir.join("shaders"),
            extra_include_dirs: Vec::new(),
            tiers,
            metal_bin_env: None,
            metallib_bin_env: None,
            const_name,
        }
    }

    /// Overrides the shader directory path.
    #[must_use]
    pub fn shaders_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.shaders_dir = dir.into();
        self
    }

    /// Adds an extra `-I` include directory.
    #[must_use]
    pub fn include_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.extra_include_dirs.push(dir.into());
        self
    }

    /// Overrides the generated Rust constant name.
    #[must_use]
    pub fn const_name(mut self, name: impl Into<String>) -> Self {
        self.const_name = name.into();
        self
    }
}

/// Compiles all `.metal` shaders described by `config` into `.metallib` files in `OUT_DIR` and
/// writes `<library_name>_metallib.rs` defining `pub const <const_name>:
/// tensa_core::TieredMetallib`.
///
/// When `CARGO_CFG_TARGET_OS != "macos"`, no Metal compiler is invoked and a stub file is not
/// compiled for Metal.
///
/// # Errors
///
/// Returns [`BuildError`] when shaders cannot be enumerated, `metal` compilation fails, or
/// `metallib` linking fails.
pub fn compile_shaders(config: &MetalBuildConfig) -> Result<BuildOutput, BuildError> {
    println!("cargo:rustc-check-cfg=cfg(has_metal41_metallib)");
    println!("cargo:rustc-check-cfg=cfg(has_metal4_metallib)");
    println!("cargo:rustc-check-cfg=cfg(has_metal2_metallib)");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=TENSA_METAL_NO_41");

    let out_dir = PathBuf::from(
        env::var("OUT_DIR").map_err(|_| BuildError("OUT_DIR is not set".to_owned()))?,
    );
    let generated_rs = out_dir.join(format!("{}_metallib.rs", config.library_name));

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        fs::write(
            &generated_rs,
            "// Metal shaders are only compiled when targeting macOS.\n",
        )
        .map_err(|e| {
            BuildError(format!(
                "failed to write stub {}: {e}",
                generated_rs.display()
            ))
        })?;
        return Ok(BuildOutput {
            generated_rs,
            has_metal2: false,
            has_metal4: false,
            has_metal41: false,
            shader_count: 0,
        });
    }

    let module_cache_dir = out_dir.join("metal-module-cache");
    fs::create_dir_all(&module_cache_dir).map_err(|e| {
        BuildError(format!(
            "failed to create module cache dir {}: {e}",
            module_cache_dir.display()
        ))
    })?;
    let cache_flag = format!("-fmodules-cache-path={}", module_cache_dir.display());

    println!("cargo:rerun-if-changed={}", config.shaders_dir.display());
    let (shader_files, header_files) = discover_sources(&config.shaders_dir)?;
    for header in &header_files {
        println!("cargo:rerun-if-changed={}", header.display());
    }
    if shader_files.is_empty() {
        return Err(BuildError(format!(
            "no .metal shader files found in {}",
            config.shaders_dir.display()
        )));
    }

    const SHARED_BF16_COMPAT_HEADER: &str = include_str!("../include/tensa_bf16_compat.h");
    let shared_include_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("include");
    let mut include_dirs = Vec::with_capacity(2 + config.extra_include_dirs.len());
    include_dirs.push(config.shaders_dir.clone());
    if shared_include_dir.is_dir() {
        println!("cargo:rerun-if-changed={}", shared_include_dir.display());
        if let Ok(entries) = fs::read_dir(&shared_include_dir) {
            for entry in entries.flatten() {
                println!("cargo:rerun-if-changed={}", entry.path().display());
            }
        }
        include_dirs.push(shared_include_dir);
    } else {
        // Fallback for shared CARGO_TARGET_DIR caches across removed git worktrees: materialize the
        // embedded shared compatibility header into OUT_DIR.
        let fallback_dir = out_dir.join("tensa-metal-include");
        fs::create_dir_all(&fallback_dir).map_err(|e| {
            BuildError(format!(
                "failed to create fallback include dir {}: {e}",
                fallback_dir.display()
            ))
        })?;
        fs::write(
            fallback_dir.join("tensa_bf16_compat.h"),
            SHARED_BF16_COMPAT_HEADER,
        )
        .map_err(|e| BuildError(format!("failed to write fallback tensa_bf16_compat.h: {e}")))?;
        include_dirs.push(fallback_dir);
    }
    include_dirs.extend(config.extra_include_dirs.iter().cloned());

    let mut metal2_file: Option<String> = None;
    let metal3_file: String;
    let mut metal4_file: Option<String> = None;
    let mut metal41_file: Option<String> = None;
    let skip_metal41 = env::var("TENSA_METAL_NO_41")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

    match config.tiers {
        ShaderTiers::LatestSingle => {
            let std_flag =
                if !skip_metal41 && probe_metal_flags(config, "-std=metal4.1", None, &cache_flag) {
                    "-std=metal4.1"
                } else if probe_metal_flags(config, "-std=metal4.0", None, &cache_flag) {
                    "-std=metal4.0"
                } else {
                    "-std=metal3.2"
                };
            let file_name = format!("{}_metal.metallib", config.library_name);
            build_metallib(
                config,
                &shader_files,
                &include_dirs,
                &out_dir,
                std_flag,
                None,
                &cache_flag,
                "single",
                &out_dir.join(&file_name),
            )?;
            metal3_file = file_name;
        }
        ShaderTiers::Metal3And4 | ShaderTiers::Metal2And3And4 => {
            if config.tiers == ShaderTiers::Metal2And3And4 {
                let (m2_std, m2_os) = if probe_metal_flags(
                    config,
                    "-std=macos-metal2.4",
                    Some("-mmacos-version-min=12.0"),
                    &cache_flag,
                ) {
                    ("-std=macos-metal2.4", "-mmacos-version-min=12.0")
                } else {
                    ("-std=metal3.0", "-mmacos-version-min=13.0")
                };
                let file_name = format!("{}_metal2.metallib", config.library_name);
                build_metallib(
                    config,
                    &shader_files,
                    &include_dirs,
                    &out_dir,
                    m2_std,
                    Some(m2_os),
                    &cache_flag,
                    "metal2",
                    &out_dir.join(&file_name),
                )?;
                println!("cargo:rustc-cfg=has_metal2_metallib");
                metal2_file = Some(file_name);
            }

            let (m3_std, m3_os) = if probe_metal_flags(
                config,
                "-std=metal3.1",
                Some("-mmacos-version-min=14.0"),
                &cache_flag,
            ) {
                ("-std=metal3.1", "-mmacos-version-min=14.0")
            } else {
                ("-std=metal3.2", "-mmacos-version-min=15.0")
            };
            let m3_name = format!("{}_metal3.metallib", config.library_name);
            build_metallib(
                config,
                &shader_files,
                &include_dirs,
                &out_dir,
                m3_std,
                Some(m3_os),
                &cache_flag,
                "metal3",
                &out_dir.join(&m3_name),
            )?;
            metal3_file = m3_name;

            if probe_metal_flags(
                config,
                "-std=metal4.0",
                Some("-mmacos-version-min=26.0"),
                &cache_flag,
            ) {
                let m4_name = format!("{}_metal4.metallib", config.library_name);
                build_metallib(
                    config,
                    &shader_files,
                    &include_dirs,
                    &out_dir,
                    "-std=metal4.0",
                    Some("-mmacos-version-min=26.0"),
                    &cache_flag,
                    "metal4",
                    &out_dir.join(&m4_name),
                )?;
                println!("cargo:rustc-cfg=has_metal4_metallib");
                metal4_file = Some(m4_name);
            }

            if !skip_metal41
                && probe_metal_flags(
                    config,
                    "-std=metal4.1",
                    Some("-mmacos-version-min=27.0"),
                    &cache_flag,
                )
            {
                let m41_name = format!("{}_metal41.metallib", config.library_name);
                build_metallib(
                    config,
                    &shader_files,
                    &include_dirs,
                    &out_dir,
                    "-std=metal4.1",
                    Some("-mmacos-version-min=27.0"),
                    &cache_flag,
                    "metal41",
                    &out_dir.join(&m41_name),
                )?;
                println!("cargo:rustc-cfg=has_metal41_metallib");
                metal41_file = Some(m41_name);
            }
        }
    }

    let m2_expr = metal2_file.as_ref().map_or_else(
        || "None".to_owned(),
        |f| format!("Some(include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{f}\")))"),
    );
    let m3_expr = format!("include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{metal3_file}\"))");
    let m4_expr = metal4_file.as_ref().map_or_else(
        || "None".to_owned(),
        |f| format!("Some(include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{f}\")))"),
    );
    let m41_expr = metal41_file.as_ref().map_or_else(
        || "None".to_owned(),
        |f| format!("Some(include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{f}\")))"),
    );

    let generated_code = format!(
        "/// AOT-compiled Apple Metal shader bundle generated by `tensa-metal-build`.\npub const \
         {const_name}: ::tensa_core::TieredMetallib = ::tensa_core::TieredMetallib {{\nname: \
         {lib_name:?},\nmetal2: {m2_expr},\nmetal3: {m3_expr},\nmetal4: {m4_expr},\nmetal41: \
         {m41_expr},\n}};\n",
        const_name = config.const_name,
        lib_name = config.library_name,
    );
    fs::write(&generated_rs, generated_code).map_err(|e| {
        BuildError(format!(
            "failed to write generated metallib module {}: {e}",
            generated_rs.display()
        ))
    })?;

    Ok(BuildOutput {
        generated_rs,
        has_metal2: metal2_file.is_some(),
        has_metal4: metal4_file.is_some(),
        has_metal41: metal41_file.is_some(),
        shader_count: shader_files.len(),
    })
}

fn discover_sources(shaders_dir: &Path) -> Result<(Vec<PathBuf>, Vec<PathBuf>), BuildError> {
    let entries = fs::read_dir(shaders_dir).map_err(|e| {
        BuildError(format!(
            "failed to read shaders directory {}: {e}",
            shaders_dir.display()
        ))
    })?;
    let mut shaders = Vec::new();
    let mut headers = Vec::new();
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        match path.extension().and_then(OsStr::to_str) {
            Some("metal") => shaders.push(path),
            Some("h") => headers.push(path),
            _ => {}
        }
    }
    shaders.sort();
    headers.sort();
    Ok((shaders, headers))
}

#[derive(Debug, Clone)]
enum ResolvedTool {
    Direct(String),
    Xcrun(&'static str),
}

impl ResolvedTool {
    fn command(&self) -> Command {
        match self {
            Self::Direct(bin) => Command::new(bin),
            Self::Xcrun(tool) => {
                let mut cmd = Command::new("xcrun");
                cmd.arg(tool);
                cmd
            }
        }
    }
}

fn resolve_tool(
    custom_env: Option<&str>,
    global_env: &str,
    xcrun_tool: &'static str,
) -> ResolvedTool {
    if let Some(env_var) = custom_env {
        println!("cargo:rerun-if-env-changed={env_var}");
        if let Ok(bin) = env::var(env_var)
            && !bin.trim().is_empty()
        {
            return ResolvedTool::Direct(bin.trim().to_owned());
        }
    }
    println!("cargo:rerun-if-env-changed={global_env}");
    if let Ok(bin) = env::var(global_env)
        && !bin.trim().is_empty()
    {
        return ResolvedTool::Direct(bin.trim().to_owned());
    }
    ResolvedTool::Xcrun(xcrun_tool)
}

fn tool_command(custom_env: Option<&str>, global_env: &str, xcrun_tool: &'static str) -> Command {
    resolve_tool(custom_env, global_env, xcrun_tool).command()
}

fn probe_metal_flags(
    config: &MetalBuildConfig,
    std_flag: &str,
    min_os_flag: Option<&str>,
    cache_flag: &str,
) -> bool {
    let mut cmd = tool_command(config.metal_bin_env.as_deref(), "TENSA_METAL_BIN", "metal");
    cmd.arg(std_flag);
    if let Some(os) = min_os_flag {
        cmd.arg(os);
    }
    cmd.args([cache_flag, "-x", "metal", "-E", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

#[allow(clippy::too_many_arguments)]
fn build_metallib(
    config: &MetalBuildConfig,
    shader_files: &[PathBuf],
    include_dirs: &[PathBuf],
    out_dir: &Path,
    std_flag: &str,
    min_os_flag: Option<&str>,
    _cache_flag: &str,
    suffix: &str,
    metallib_path: &Path,
) -> Result<(), BuildError> {
    let metal_tool = resolve_tool(config.metal_bin_env.as_deref(), "TENSA_METAL_BIN", "metal");
    let mut jobs = Vec::with_capacity(shader_files.len());
    let mut air_files = Vec::with_capacity(shader_files.len());
    for shader in shader_files {
        println!("cargo:rerun-if-changed={}", shader.display());
        let stem = shader
            .file_stem()
            .and_then(OsStr::to_str)
            .ok_or_else(|| BuildError(format!("invalid shader filename: {}", shader.display())))?;
        let air_path = out_dir.join(format!("{stem}_{suffix}.air"));
        jobs.push((shader.as_path(), air_path.clone()));
        air_files.push(air_path);
    }

    let max_workers = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(jobs.len().max(1));
    let worker_cache_flags: Vec<String> = (0..max_workers)
        .map(|worker_id| {
            let dir = out_dir
                .join("metal-module-cache")
                .join(format!("w{worker_id}"));
            fs::create_dir_all(&dir).map_err(|e| {
                BuildError(format!(
                    "failed to create worker module cache dir {}: {e}",
                    dir.display()
                ))
            })?;
            Ok(format!("-fmodules-cache-path={}", dir.display()))
        })
        .collect::<Result<Vec<_>, BuildError>>()?;

    let next_idx = AtomicUsize::new(0);
    let first_err: Mutex<Option<BuildError>> = Mutex::new(None);

    thread::scope(|scope| {
        for worker_cache in &worker_cache_flags {
            let jobs_ref = &jobs;
            let metal_tool_ref = &metal_tool;
            let next_ref = &next_idx;
            let err_ref = &first_err;
            scope.spawn(move || {
                loop {
                    if err_ref.lock().is_ok_and(|g| g.is_some()) {
                        break;
                    }
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    let Some((shader, air_path)) = jobs_ref.get(idx) else {
                        break;
                    };
                    if let Err(err) = compile_metal_to_air(
                        metal_tool_ref,
                        shader,
                        include_dirs,
                        air_path,
                        std_flag,
                        min_os_flag,
                        worker_cache,
                    ) {
                        if let Ok(mut slot) = err_ref.lock()
                            && slot.is_none()
                        {
                            *slot = Some(err);
                        }
                        break;
                    }
                }
            });
        }
    });

    if let Ok(mut slot) = first_err.lock()
        && let Some(err) = slot.take()
    {
        return Err(err);
    }

    let status = tool_command(
        config.metallib_bin_env.as_deref(),
        "TENSA_METALLIB_BIN",
        "metallib",
    )
    .args(&air_files)
    .arg("-o")
    .arg(metallib_path)
    .status()
    .map_err(|e| BuildError(format!("failed to invoke metallib: {e}")))?;

    if !status.success() {
        return Err(BuildError(format!(
            "metallib ({std_flag}) failed while linking {}",
            metallib_path.display()
        )));
    }
    Ok(())
}

fn compile_metal_to_air(
    metal_tool: &ResolvedTool,
    shader: &Path,
    include_dirs: &[PathBuf],
    air_path: &Path,
    std_flag: &str,
    min_os_flag: Option<&str>,
    cache_flag: &str,
) -> Result<(), BuildError> {
    let mut cmd = metal_tool.command();
    cmd.arg(std_flag);
    if let Some(os) = min_os_flag {
        cmd.arg(os);
    }
    cmd.args(["-O2", "-ffast-math", cache_flag]);
    for dir in include_dirs {
        cmd.arg("-I").arg(dir);
    }
    cmd.arg("-c").arg(shader).arg("-o").arg(air_path);

    let status = cmd
        .status()
        .map_err(|e| BuildError(format!("failed to invoke metal compiler: {e}")))?;
    if !status.success() {
        return Err(BuildError(format!(
            "metal compiler ({std_flag}) failed for {}",
            shader.display()
        )));
    }
    Ok(())
}
