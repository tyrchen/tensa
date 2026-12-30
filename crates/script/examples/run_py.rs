//! Minimal standalone runner for `tensa-script` scripts (`clade:DES-575`).
#![forbid(unsafe_code)]

use std::{io::Write, path::PathBuf};

use tensa_script::{ScriptConfig, ScriptDevice, run_file, run_script};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut device = ScriptDevice::Auto;
    let mut code: Option<String> = None;
    let mut script_path: Option<PathBuf> = None;
    let mut allowed_dirs: Vec<PathBuf> = Vec::new();
    let mut script_args: Vec<String> = Vec::new();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--device" => {
                let val = args.next().ok_or("missing value after --device")?;
                device = val.parse()?;
            }
            "--allow-dir" => {
                let val = args.next().ok_or("missing value after --allow-dir")?;
                allowed_dirs.push(PathBuf::from(val));
            }
            "-c" | "--code" => {
                code = Some(args.next().ok_or("missing value after -c/--code")?);
            }
            "--" => {
                script_args.extend(args);
                break;
            }
            other => {
                script_path = Some(PathBuf::from(other));
            }
        }
    }

    let mut argv = Vec::with_capacity(script_args.len() + 1);
    if let Some(ref p) = script_path {
        argv.push(p.display().to_string());
    } else {
        argv.push("<inline>".to_owned());
    }
    argv.extend(script_args);

    let cfg = ScriptConfig {
        device,
        stream_stdout: true,
        allowed_dirs,
        argv,
        ..Default::default()
    };

    let report = if let Some(src) = code {
        run_script(&src, "<inline>", cfg)?
    } else if let Some(path) = script_path {
        run_file(&path, cfg)?
    } else {
        return Err(
            "usage: run_py [--device auto|cpu|metal|cuda] [--allow-dir <dir>] (<script.py> | -c \
             '<code>') [-- <args>]"
                .into(),
        );
    };

    let mut err = std::io::stderr().lock();
    let _ = writeln!(
        err,
        "[tensa-script] device={} elapsed={:.2}ms live_bytes={} peak_live_bytes={} cache_hits={} \
         cache_misses={}",
        report.device,
        report.elapsed.as_secs_f64() * 1000.0,
        report.allocator_stats.live_bytes,
        report.allocator_stats.peak_live_bytes,
        report.allocator_stats.cache_hits,
        report.allocator_stats.cache_misses,
    );
    Ok(())
}
