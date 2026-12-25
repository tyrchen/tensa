## Summary

<!-- Describe what changed and why. Cite relevant Clade docs (`clade:DES-...`, `clade:RES-...`). -->

## Type System & Module Boundary Review

- [ ] **No primitive obsession at public boundaries**: domain invariants use strongly-typed newtypes (`LearningRate`, `WeightDecay`, `Epsilon`, `Probability`, `Axis`, `NonZeroDim`, `ByteSize`, `Seed`, `TrainPhase`) or validated constructors rather than raw unchecked scalars.
- [ ] **Clear module & trait boundaries**: no new monolithic source file (`> 1,100` lines in core training crates; verified by `make check-boundaries-static`), no `#![forbid(unsafe_code)]` regressions, and no product-specific logic leaked into general open-source platform crates.

## Non-Negotiable Full Lifecycle Closure Checklist (`clade:DES-504`)

Every PR touching runtime, training, backend, or stateful components **must** close all 6 lifecycle stages before merge:

- [ ] **1. Construct & Validate**: invalid configs, zero/negative dims, out-of-range hyperparameters, or malformed inputs are rejected at the boundary (tested with negative/error test cases).
- [ ] **2. Execute & Cross-Backend Parity**: deterministic execution verified across applicable backends (CPU / Apple Metal / CUDA compile) with numerical parity or finite-difference checks.
- [ ] **3. Async Sync & Error Safety**: queued GPU commands / transfer streams flush cleanly before host readback, cross-engine dispatch, and error propagation; no silent error swallowing or production `unwrap()`/`expect()`.
- [ ] **4. Persist & Resume**: stateful modules, optimizers, samplers, and checkpoints round-trip cleanly (Safetensors/JSON) and reproduce identical predictions / resumed trajectories (including post-step parameter cache invalidation).
- [ ] **5. Cancel & Zero-Leak Reclaim**: cancellation, drop, and `ResourceLifecycle::reclaim_idle()` strictly reclaim all device/host allocations (`live_bytes == 0 && cached_bytes == 0`, verified by `cargo test -p tensa --test lifecycle_closure`).
- [ ] **6. Guard & Observe**: `make check-boundaries-static`, `cargo +nightly fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `--features cuda` check, and (when performance-sensitive) reproducible benchmark evidence recorded.

## Verification

- [ ] `make check-boundaries-static`
- [ ] `cargo test -p tensa --test lifecycle_closure -- --test-threads=1`
- [ ] `cargo clippy --all-targets -- -D warnings`
- [ ] `cargo check --features cuda` (affected crates)
- [ ] `cargo +nightly fmt --all -- --check`
