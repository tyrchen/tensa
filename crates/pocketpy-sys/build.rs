//! Builds the amalgamated PocketPy v2.2.1 C11 runtime and thin helper shim.

fn main() {
    println!("cargo:rerun-if-changed=vendor/pocketpy.c");
    println!("cargo:rerun-if-changed=vendor/pocketpy.h");
    println!("cargo:rerun-if-changed=vendor/pkpy_helpers.c");

    let mut build = cc::Build::new();
    build
        .std("c11")
        .include("vendor")
        .file("vendor/pocketpy.c")
        .file("vendor/pkpy_helpers.c")
        .define("PK_ENABLE_THREADS", "1")
        .define("PK_ENABLE_OS", "0")
        .define("PK_ENABLE_DLL", "0")
        .define("PK_ENABLE_WATCHDOG", "1")
        .warnings(false);

    if cfg!(target_os = "linux") {
        // PocketPy uses math functions (`sqrt`, `pow`, etc.) from libm on Linux.
        println!("cargo:rustc-link-lib=m");
    }

    build.compile("tensa_pocketpy");
}
