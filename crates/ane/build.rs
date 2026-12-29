//! Compile the macOS Objective-C bridge for Direct Apple Neural Engine + zero-copy IOSurface/Metal.
fn main() {
    #[cfg(target_os = "macos")]
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rerun-if-changed=src/direct.m");
        cc::Build::new()
            .file("src/direct.m")
            .flag("-fobjc-arc")
            .flag("-fblocks")
            .compile("tensa_ane_direct");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=IOSurface");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=objc");
    }
}
