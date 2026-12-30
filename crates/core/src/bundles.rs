//! Kernel source and precompiled metallib bundle descriptors shared by all [`crate::Backend`]
//! implementations (`clade:DES-439`, `clade:RFC-109`).
#![forbid(unsafe_code)]

/// Multi-tier AOT-compiled Apple Metal `.metallib` bundle embedded by a model crate.
///
/// `tensa-metal` chooses the highest tier supported by the active device and SDK.
#[derive(Debug, Clone, Copy)]
pub struct TieredMetallib {
    /// Logical library name for diagnostics (e.g. `"qwen4"`, `"voxcpm"`).
    pub name: &'static str,
    /// Optional Metal 2.4 compatibility library (`macOS 12.0+`).
    pub metal2: Option<&'static [u8]>,
    /// Always-available portable Metal 3.1/3.2 (or baseline) library.
    pub metal3: &'static [u8],
    /// Optional Metal 4.0 NAX library (`M5+` / `macOS 26.0+`).
    pub metal4: Option<&'static [u8]>,
    /// Optional Metal 4.1 hardware multi-plane MXFP4/W4A8 NAX library (`M5+` / `macOS 27.0+`).
    pub metal41: Option<&'static [u8]>,
}

impl TieredMetallib {
    /// Wraps a single AOT-compiled `.metallib` slice when a model ships one baseline library.
    #[must_use]
    pub const fn single(name: &'static str, bytes: &'static [u8]) -> Self {
        Self {
            name,
            metal2: None,
            metal3: bytes,
            metal4: None,
            metal41: None,
        }
    }
}

/// Embedded CUDA C++ source bundle compiled once per device via NVRTC into a
/// [`crate::KernelLibrary`].
#[derive(Debug, Clone, Copy)]
pub struct CudaSourceBundle {
    /// Program name reported by NVRTC diagnostics (e.g. `"qwen4_kernels.cu"`).
    pub name: &'static str,
    /// Shared header filename stripped from `#include "..."` directives (e.g. `"common.cuh"`).
    pub prelude_name: &'static str,
    /// Shared prelude source prepended to the combined translation unit.
    pub prelude: &'static str,
    /// Individual kernel source files `(filename, source)` in translation-unit order.
    pub sources: &'static [(&'static str, &'static str)],
}

impl CudaSourceBundle {
    /// Total byte length of the prelude and all embedded kernel source files.
    #[must_use]
    pub fn source_bytes(&self) -> usize {
        self.sources
            .iter()
            .fold(self.prelude.len(), |acc, (_, src)| {
                acc.saturating_add(src.len())
            })
    }

    /// Concatenates the prelude and every kernel file into one NVRTC translation unit, stripping
    /// per-file `#include "<prelude_name>"` lines and preserving `#line` markers so diagnostics
    /// point back to the original source files.
    #[must_use]
    pub fn translation_unit(&self) -> String {
        let include_directive = format!("#include \"{}\"", self.prelude_name);
        let mut unit =
            String::with_capacity(self.source_bytes().saturating_add(self.sources.len() * 64));
        if !self.prelude.is_empty() {
            unit.push_str("#line 1 \"");
            unit.push_str(self.prelude_name);
            unit.push_str("\"\n");
            unit.push_str(self.prelude);
        }
        for &(name, src) in self.sources {
            unit.push_str("\n#line 1 \"");
            unit.push_str(name);
            unit.push_str("\"\n");
            for line in src.lines() {
                if !self.prelude_name.is_empty() && line.trim() == include_directive {
                    unit.push('\n');
                } else {
                    unit.push_str(line);
                    unit.push('\n');
                }
            }
        }
        unit
    }
}

#[cfg(test)]
mod tests {
    use super::CudaSourceBundle;

    #[test]
    fn test_should_strip_prelude_includes_and_emit_line_markers() {
        const BUNDLE: CudaSourceBundle = CudaSourceBundle {
            name: "test.cu",
            prelude_name: "common.cuh",
            prelude: "typedef unsigned int u32;\n",
            sources: &[
                ("a.cu", "#include \"common.cuh\"\n__global__ void ka() {}\n"),
                ("b.cu", "#include \"common.cuh\"\n__global__ void kb() {}\n"),
            ],
        };
        let unit = BUNDLE.translation_unit();
        assert!(!unit.contains("#include \"common.cuh\""));
        assert!(unit.contains("#line 1 \"common.cuh\""));
        assert!(unit.contains("#line 1 \"a.cu\""));
        assert!(unit.contains("#line 1 \"b.cu\""));
        assert!(BUNDLE.source_bytes() > 0);
    }
}
