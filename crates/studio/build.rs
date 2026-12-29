//! Detects whether the built Tensa Studio bundle (`web-dist/index.html` for published crates or
//! `../../apps/studio/dist/index.html` in workspace builds) is present at compile time so
//! `tensa-studio` can embed it cleanly without breaking clean-checkout Cargo builds.
#![allow(clippy::disallowed_methods)]

use std::{fs, path::Path};

fn main() {
    println!("cargo::rustc-check-cfg=cfg(tensa_embedded_studio)");
    println!("cargo::rustc-check-cfg=cfg(tensa_embedded_studio_local)");

    let local_dist = Path::new("web-dist");
    println!("cargo::rerun-if-changed=web-dist");
    if local_dist.join("index.html").is_file() {
        watch_tree(local_dist);
        println!("cargo::rustc-cfg=tensa_embedded_studio_local");
        return;
    }

    let dist_dir = Path::new("../../apps/studio/dist");
    println!("cargo::rerun-if-changed=../../apps/studio/dist");
    println!("cargo::rerun-if-changed=../../apps/studio/dist/index.html");
    if dist_dir.is_dir() {
        watch_tree(dist_dir);
    }
    if dist_dir.join("index.html").is_file() {
        println!("cargo::rustc-cfg=tensa_embedded_studio");
    }
}

fn watch_tree(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        println!("cargo::rerun-if-changed={}", path.display());
        if path.is_dir() {
            watch_tree(&path);
        }
    }
}
