build:
	@cargo build --workspace

bench-quant:
	@cargo run --release -p tensa-qwen4-backend --example m0_quant_bench

bench-ops:
	@cargo run --release -p tensa-qwen4-backend --example m1_ops_bench

bench-kernels:
	@cargo run --release -p tensa-qwen4 --example m4_decode_kernels_bench

bench-decode:
	@cargo run --release -p tensa-qwen4 --example m2_greedy_decode -- $(MODEL_DIR) $(TOKENIZER_JSON) $(or $(DENSE_BITS),native) $(or $(MAX_TOKENS),256)

bench-mtp:
	@cargo run --release -p tensa-qwen4 --example m3_mtp_shootout -- $(MODEL_DIR) $(TOKENIZER_JSON) $(or $(DENSE_BITS),native) $(or $(K),2)

bench-inkling2:
	@cargo run --release -p inkling2-conformance --example inkling2_bench

bench-nemotron:
	@cargo run --release -p nemotron-conformance --example nemotron_bench

bench-metal-shootout:
	@python3 benchmarks/run_metal_shootout.py

bench-cuda-shootout:
	@python3 benchmarks/run_cuda_shootout.py $(CUDA_BENCH_ARGS)

golden-check:
	@QWEN4_MODEL_DIR=$(MODEL_DIR) cargo test --release -p tensa-qwen4 --test golden_greedy -- --ignored --test-threads=1

golden-record:
	@QWEN4_MODEL_DIR=$(MODEL_DIR) QWEN4_TOKENIZER_JSON=$(TOKENIZER_JSON) QWEN4_GOLDEN_RECORD=1 \
		cargo test --release -p tensa-qwen4 --test golden_greedy -- --ignored --test-threads=1

web-install:
	@cd apps/studio && pnpm install

web-dev:
	@cd apps/studio && pnpm dev

web-build:
	@cd apps/studio && pnpm build

studio-build: web-build

tensa-hardware:
	@cargo run -p tensa-cli -- hardware

tensa-serve: web-build
	@cargo run --release -p tensa-cli -- serve

build-cli: web-build
	@cargo build --release -p tensa-cli --bin tensa

# Optional slim M1-M4 (macOS 14-15 / Metal 3.1 + 4.0) binary omitting the Metal 4.1 AOT slice.
# Note: the default `build-cli` / `package-release` universal binary already supports M1-M5+
# with zero hard-linked `MTL4` symbols via dynamic class lookup and tiered `.metallib`.
build-cli-macos-compat: web-build
	@TENSA_METAL_NO_41=1 cargo build --release -p tensa-cli --bin tensa

install: web-build
	@cargo install --path apps/cli --locked

package-release: build-cli
	@VERSION=$$(sed -n '/^\[workspace\.package\]/,/^\[/s/^version = "\([^"]*\)"/\1/p' Cargo.toml | head -n 1); \
	TARGET_DIR=$$(cargo metadata --no-deps --format-version 1 | python3 -c "import json,sys; print(json.load(sys.stdin)['target_directory'])"); \
	BIN="$$TARGET_DIR/release/tensa"; \
	if [ ! -f "$$BIN" ]; then echo "tensa binary not found at $$BIN" >&2; exit 1; fi; \
	PKG="tensa-v$$VERSION-aarch64-apple-darwin"; \
	STAGE="$$TARGET_DIR/release-dist/$$PKG"; \
	rm -rf "$$STAGE" "$$TARGET_DIR/release-dist/$$PKG.tar.gz" "$$TARGET_DIR/release-dist/$$PKG.tar.gz.sha256"; \
	mkdir -p "$$STAGE"; \
	cp "$$BIN" "$$STAGE/tensa"; \
	cp README.md README.zh-CN.md LICENSE CHANGELOG.md "$$STAGE/"; \
	chmod +x "$$STAGE/tensa"; \
	COPYFILE_DISABLE=1 tar --no-xattrs -C "$$TARGET_DIR/release-dist" -czf "$$TARGET_DIR/release-dist/$$PKG.tar.gz" "$$PKG"; \
	(cd "$$TARGET_DIR/release-dist" && shasum -a 256 "$$PKG.tar.gz" > "$$PKG.tar.gz.sha256"); \
	ls -lh "$$BIN" "$$TARGET_DIR/release-dist/$$PKG.tar.gz" "$$TARGET_DIR/release-dist/$$PKG.tar.gz.sha256"

package-release-linux-cuda: web-build
	@VERSION=$$(sed -n '/^\[workspace\.package\]/,/^\[/s/^version = "\([^"]*\)"/\1/p' Cargo.toml | head -n 1); \
	RUST_VER=$$(sed -n 's/^channel = "\([^"]*\)"/\1/p' rust-toolchain.toml | head -n 1); \
	TARGET_DIR=$$(cargo metadata --no-deps --format-version 1 | python3 -c "import json,sys; print(json.load(sys.stdin)['target_directory'])"); \
	DIST_DIR="$$TARGET_DIR/release-dist"; \
	mkdir -p "$$DIST_DIR"; \
	PKG="tensa-v$$VERSION-x86_64-unknown-linux-gnu-cuda"; \
	docker run --rm --platform linux/arm64 \
		-v "$$(pwd):/src:ro" \
		-v "$$DIST_DIR:/dist" \
		-v tensa-linux-arm64-cargo:/root/.cargo \
		-v tensa-linux-arm64-rustup:/root/.rustup \
		-v tensa-linux-arm64-target:/build/target \
		-e CARGO_TARGET_DIR=/build/target \
		-e PKG="$$PKG" \
		-e RUST_VER="$$RUST_VER" \
		-e CC_x86_64_unknown_linux_gnu=x86_64-linux-gnu-gcc \
		-e CXX_x86_64_unknown_linux_gnu=x86_64-linux-gnu-g++ \
		-e AR_x86_64_unknown_linux_gnu=x86_64-linux-gnu-ar \
		-e CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=x86_64-linux-gnu-gcc \
		ubuntu:22.04 bash -lc 'set -euo pipefail; \
			apt-get update && apt-get install -y --no-install-recommends ca-certificates curl build-essential cmake pkg-config gcc-x86-64-linux-gnu g++-x86-64-linux-gnu libc6-dev-amd64-cross; \
			export PATH="/root/.cargo/bin:$$PATH"; \
			if [ ! -x /root/.cargo/bin/rustup ]; then \
				curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "$$RUST_VER"; \
			fi; \
			rustup toolchain install "$$RUST_VER" --profile minimal; \
			rustup default "$$RUST_VER"; \
			rustup target add x86_64-unknown-linux-gnu; \
			cd /src; \
			cargo build --release --locked --target x86_64-unknown-linux-gnu -p tensa-cli --features cuda --bin tensa; \
			STAGE="/tmp/$$PKG"; \
			rm -rf "$$STAGE" "/dist/$$PKG.tar.gz" "/dist/$$PKG.tar.gz.sha256"; \
			mkdir -p "$$STAGE"; \
			cp /build/target/x86_64-unknown-linux-gnu/release/tensa "$$STAGE/tensa"; \
			cp README.md README.zh-CN.md LICENSE CHANGELOG.md "$$STAGE/"; \
			chmod 755 "$$STAGE/tensa"; \
			tar -C /tmp -czf "/dist/$$PKG.tar.gz" "$$PKG"; \
			(cd /dist && sha256sum "$$PKG.tar.gz" > "$$PKG.tar.gz.sha256"); \
			ls -lh "/dist/$$PKG.tar.gz" "/dist/$$PKG.tar.gz.sha256"'

package-release-linux-arm64-cuda: web-build
	@VERSION=$$(sed -n '/^\[workspace\.package\]/,/^\[/s/^version = "\([^"]*\)"/\1/p' Cargo.toml | head -n 1); \
	RUST_VER=$$(sed -n 's/^channel = "\([^"]*\)"/\1/p' rust-toolchain.toml | head -n 1); \
	TARGET_DIR=$$(cargo metadata --no-deps --format-version 1 | python3 -c "import json,sys; print(json.load(sys.stdin)['target_directory'])"); \
	DIST_DIR="$$TARGET_DIR/release-dist"; \
	mkdir -p "$$DIST_DIR"; \
	PKG="tensa-v$$VERSION-aarch64-unknown-linux-gnu-cuda"; \
	docker run --rm --platform linux/arm64 \
		-v "$$(pwd):/src:ro" \
		-v "$$DIST_DIR:/dist" \
		-v tensa-linux-arm64-cargo:/root/.cargo \
		-v tensa-linux-arm64-rustup:/root/.rustup \
		-v tensa-linux-arm64-target:/build/target \
		-e CARGO_TARGET_DIR=/build/target \
		-e PKG="$$PKG" \
		-e RUST_VER="$$RUST_VER" \
		ubuntu:22.04 bash -lc 'set -euo pipefail; \
			apt-get update && apt-get install -y --no-install-recommends ca-certificates curl build-essential cmake pkg-config; \
			export PATH="/root/.cargo/bin:$$PATH"; \
			if [ ! -x /root/.cargo/bin/rustup ]; then \
				curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "$$RUST_VER"; \
			fi; \
			rustup toolchain install "$$RUST_VER" --profile minimal; \
			rustup default "$$RUST_VER"; \
			cd /src; \
			cargo build --release --locked -p tensa-cli --features cuda --bin tensa; \
			/build/target/release/tensa --version; \
			STAGE="/tmp/$$PKG"; \
			rm -rf "$$STAGE" "/dist/$$PKG.tar.gz" "/dist/$$PKG.tar.gz.sha256"; \
			mkdir -p "$$STAGE"; \
			cp /build/target/release/tensa "$$STAGE/tensa"; \
			cp README.md README.zh-CN.md LICENSE CHANGELOG.md "$$STAGE/"; \
			chmod 755 "$$STAGE/tensa"; \
			tar -C /tmp -czf "/dist/$$PKG.tar.gz" "$$PKG"; \
			(cd /dist && sha256sum "$$PKG.tar.gz" > "$$PKG.tar.gz.sha256"); \
			ls -lh "/dist/$$PKG.tar.gz" "/dist/$$PKG.tar.gz.sha256"'

serve: web-build
	@cargo run --release -p tensa-cli -- serve \
		$(if $(CONFIG),--config $(CONFIG),) \
		$(if $(MODEL_DIR),--qwen4-model-dir $(MODEL_DIR),) \
		$(if $(TOKENIZER),--tokenizer $(TOKENIZER),) \
		$(if $(LISTEN),--bind $(LISTEN),) \
		$(if $(WEB_DIR),--studio-dir $(WEB_DIR),)

CUDA_SESSION ?= q4cuda
CUDA_ARCH ?= sm_89
CUDA_FILES ?= $(notdir $(wildcard models/qwen4/crates/backend/kernels/*.cu))
CUDA_REMOTE_DIR ?= /content/q4k
CUDA_SRC_DIR ?= /content/q4src
CUDA_TEST_ARGS ?=
CUDA_MODEL_DIR ?= /content/model
CUDA_TOKENIZER_JSON ?= /content/tokenizer.json
CUDA_TARBALL ?= $(patsubst %/,%,$(or $(TMPDIR),/tmp))/qwen4-rs-cuda-src.tgz

cuda-kernels-check:
	@colab upload -s $(CUDA_SESSION) models/qwen4/crates/backend/kernels/common.cuh $(CUDA_REMOTE_DIR)/common.cuh >/dev/null
	@for f in $(CUDA_FILES); do colab upload -s $(CUDA_SESSION) models/qwen4/crates/backend/kernels/$$f $(CUDA_REMOTE_DIR)/$$f >/dev/null || exit 1; done
	@printf 'import subprocess\nr = subprocess.run(["bash", "-c", "cd $(CUDA_REMOTE_DIR) && for f in $(CUDA_FILES); do nvcc -arch=$(CUDA_ARCH) -std=c++17 --ptx --Werror all-warnings -o /dev/null $$f || exit 1; done && echo CUDA_KERNELS_OK"], capture_output=True, text=True)\nprint(r.stdout + r.stderr)\n' | colab exec -s $(CUDA_SESSION) --timeout 600

cuda-sync:
	@git ls-files -co --exclude-standard | grep -v '^vendors/' | while read -r f; do [ -e "$$f" ] && echo "$$f"; done | COPYFILE_DISABLE=1 tar --no-xattrs -czf $(CUDA_TARBALL) -T -
	@colab upload -s $(CUDA_SESSION) $(CUDA_TARBALL) $(CUDA_SRC_DIR).tgz >/dev/null
	@printf 'import subprocess\nr = subprocess.run(["bash", "-c", "mkdir -p $(CUDA_SRC_DIR) && cd $(CUDA_SRC_DIR) && find . -path ./target -prune -o -type f -print0 | xargs -0 rm -f && tar -xzf $(CUDA_SRC_DIR).tgz && echo CUDA_SYNC_OK"], capture_output=True, text=True)\nprint(r.stdout + r.stderr)\n' | colab exec -s $(CUDA_SESSION) --timeout 600

cuda-test: cuda-sync
	@printf 'import subprocess\nr = subprocess.run(["bash", "-c", "cd $(CUDA_SRC_DIR) && $$HOME/.cargo/bin/cargo test --release -p tensa-qwen4-backend --features cuda -- --include-ignored --test-threads=1 $(CUDA_TEST_ARGS) 2>&1 | grep -v Compiling | tail -150"], capture_output=True, text=True)\nprint(r.stdout + r.stderr)\n' | colab exec -s $(CUDA_SESSION) --timeout 3600

cuda-bench-kernels: cuda-sync
	@printf 'import subprocess\nr = subprocess.run(["bash", "-c", "cd $(CUDA_SRC_DIR) && $$HOME/.cargo/bin/cargo run --release -p tensa-qwen4 --example m4_decode_kernels_bench 2>&1 | grep -v Compiling | tail -40"], capture_output=True, text=True)\nprint(r.stdout + r.stderr)\n' | colab exec -s $(CUDA_SESSION) --timeout 3600

cuda-golden-record: cuda-sync
	@printf 'import subprocess\nr = subprocess.run(["bash", "-c", "cd $(CUDA_SRC_DIR) && QWEN4_MODEL_DIR=$(CUDA_MODEL_DIR) QWEN4_TOKENIZER_JSON=$(CUDA_TOKENIZER_JSON) QWEN4_GOLDEN_RECORD=1 $$HOME/.cargo/bin/cargo test --release -p tensa-qwen4 --test golden_greedy -- --ignored --test-threads=1 2>&1 | grep -v Compiling | tail -30"], capture_output=True, text=True)\nprint(r.stdout + r.stderr)\n' | colab exec -s $(CUDA_SESSION) --timeout 3600
	@colab download -s $(CUDA_SESSION) $(CUDA_SRC_DIR)/crates/engine/tests/fixtures/golden_greedy_oq4e_mtp_cuda.json crates/engine/tests/fixtures/golden_greedy_oq4e_mtp_cuda.json

cuda-golden-check: cuda-sync
	@printf 'import subprocess\nr = subprocess.run(["bash", "-c", "cd $(CUDA_SRC_DIR) && QWEN4_MODEL_DIR=$(CUDA_MODEL_DIR) RUST_LOG=info $$HOME/.cargo/bin/cargo test --release -p tensa-qwen4 --test golden_greedy -- --ignored --test-threads=1 --nocapture 2>&1 | grep -v Compiling | tail -60"], capture_output=True, text=True)\nprint(r.stdout + r.stderr)\n' | colab exec -s $(CUDA_SESSION) --timeout 3600

check:
	@cargo check --workspace --all-targets --all-features

fmt:
	@cargo +nightly fmt --all

lint:
	@cargo +nightly fmt --all -- --check
	@cargo clippy --workspace --all-targets --all-features -- -D warnings

test:
	@cargo nextest run --workspace --all-features
	@cargo test --workspace --all-features --doc

audit:
	@cargo audit
	@cargo deny check

ci: lint test audit

doc-backend:
	@if command -v clade >/dev/null 2>&1 && clade auth status --json 2>/dev/null | grep -q '"origin"'; then \
		echo clade; \
	elif command -v clade >/dev/null 2>&1; then \
		echo "clade is installed but not logged in: run 'clade login' (or 'clade doctor')" >&2; \
		exit 1; \
	else \
		echo local; \
	fi

check-agent-sync:
	@test -f AGENTS.md || { echo "Missing AGENTS.md"; exit 1; }

# Enforce core training platform module granularity (<= 1100 lines/file), `#![forbid(unsafe_code)]`
# boundaries (`clade:DES-504`), single-source external path validation (`clade:RFC-159`), and the
# permanent Model-Private Shader Ratchet Gate (zero new `.cu`/`.cuh`/`.metal` files under `models/`).
check-boundaries-static: check-hub-safety check-model-shader-ratchet
	@python3 -c 'import pathlib, sys; \
	roots = ["crates/core/src", "crates/hub/src", "crates/cpu/src", "crates/cuda/src", "crates/metal/src", "crates/metal-build/src", "crates/pocketpy-sys/src", "crates/ops/src", "crates/guidance/src", "crates/runtime/src", "crates/model-kit/src", "crates/tensor/src", "crates/autograd/src", "crates/graph/src", "crates/nn/src", "crates/optim/src", "crates/data/src", "crates/dist/src", "crates/audio-train/src", "crates/vision-train/src", "crates/import/src", "crates/lm-train/src", "crates/script/src", "crates/tensa/src", "crates/conformance/src", "crates/server/src", "crates/studio/src", "crates/server-builtins/src", "apps/cli/src", "models/qwen4/crates/engine/src", "models/qwen4/crates/backend/src", "models/qwen4/crates/conformance/src", "models/strands-decider/crates/engine/src"]; \
	bad = []; \
	[bad.append((str(p), len(p.read_text().splitlines()))) for r in roots for p in pathlib.Path(r).rglob("*.rs") if len(p.read_text().splitlines()) > 1100]; \
	bad and (print("Boundary violation (>1100 lines):", bad, file=sys.stderr) or sys.exit(1)); \
	print("Boundary gate OK: all crates/, apps/cli/src, and locked model modules <= 1100 lines")'

# Permanent Model-Private Shader Ratchet Gate: forbid adding ANY new `.cu`/`.cuh`/`.metal` files
# under `models/` outside this exact shrinking allowlist. Reusable kernels MUST live in `crates/ops`.
define CHECK_MODEL_SHADER_RATCHET_PY
import pathlib, sys

ALLOWLIST = {
    "models/ace-music/crates/engine/cuda/decoder_ops.cu",
    "models/ace-music/crates/engine/cuda/dense_ops.cu",
    "models/ace-music/crates/engine/cuda/dit_ops.cu",
    "models/ace-music/crates/engine/cuda/gdn_attn_ops.cu",
    "models/ace-music/crates/engine/shaders/decoder_ops.metal",
    "models/ace-music/crates/engine/shaders/dense_ops.metal",
    "models/ace-music/crates/engine/shaders/dit_ops.metal",
    "models/ace-music/crates/engine/shaders/gdn_attn_ops.metal",
    "models/cohere-asr/crates/engine/cuda/align_ops.cu",
    "models/cohere-asr/crates/engine/cuda/conformer_ops.cu",
    "models/cohere-asr/crates/engine/cuda/decoder_ops.cu",
    "models/cohere-asr/crates/engine/cuda/dense_ops.cu",
    "models/cohere-asr/crates/engine/shaders/align_ops.metal",
    "models/cohere-asr/crates/engine/shaders/conformer_ops.metal",
    "models/cohere-asr/crates/engine/shaders/decoder_ops.metal",
    "models/cohere-asr/crates/engine/shaders/dense_ops.metal",
    "models/fish-realtime/crates/engine/kernels/fish_audio.cu",
    "models/fish-realtime/crates/engine/shaders/fish_audio.metal",
    "models/gemma4/crates/backbone/kernels/gemma4.cu",
    "models/gemma4/crates/backbone/shaders/gemma4.metal",
    "models/groova/crates/engine/cuda/groova_kernels.cu",
    "models/groova/crates/engine/shaders/groova_kernels.metal",
    "models/index-tts/crates/engine/cuda/asr_f16_ops.cu",
    "models/index-tts/crates/engine/cuda/attention_ops.cu",
    "models/index-tts/crates/engine/cuda/conv_audio_ops.cu",
    "models/index-tts/crates/engine/cuda/dense_ops.cu",
    "models/index-tts/crates/engine/shaders/asr_f16_ops.metal",
    "models/index-tts/crates/engine/shaders/attention_ops.metal",
    "models/index-tts/crates/engine/shaders/conv_audio_ops.metal",
    "models/index-tts/crates/engine/shaders/dense_ops.metal",
    "models/inkling2/crates/engine/cuda/inkling2_fa.cu",
    "models/inkling2/crates/engine/cuda/inkling2_ops.cu",
    "models/inkling2/crates/engine/shaders/inkling2_fa.metal",
    "models/inkling2/crates/engine/shaders/inkling2_ops.metal",
    "models/ltx/crates/engine/cuda/attention_ops.cu",
    "models/ltx/crates/engine/cuda/linear_ops.cu",
    "models/ltx/crates/engine/cuda/norm_elem_ops.cu",
    "models/ltx/crates/engine/cuda/vae_ops.cu",
    "models/ltx/crates/engine/shaders/attention_ops.metal",
    "models/ltx/crates/engine/shaders/linear_ops.metal",
    "models/ltx/crates/engine/shaders/norm_elem_ops.metal",
    "models/ltx/crates/engine/shaders/vae_ops.metal",
    "models/movieroll/crates/engine/cuda/movieroll_kernels.cu",
    "models/movieroll/crates/engine/shaders/movieroll_kernels.metal",
    "models/qwen4/crates/backend/kernels/common.cuh",
    "models/qwen4/crates/backend/kernels/dflash2_ops.cu",
    "models/qwen4/crates/backend/kernels/gdn_ops.cu",
    "models/qwen4/crates/backend/kernels/hc_ops.cu",
    "models/qwen4/crates/backend/kernels/marlin_ops.cu",
    "models/qwen4/crates/backend/kernels/moe_ops.cu",
    "models/qwen4/crates/backend/kernels/mtp_ops.cu",
    "models/qwen4/crates/backend/kernels/ple_and_sample.cu",
    "models/qwen4/crates/backend/kernels/qmv_affine.cu",
    "models/qwen4/crates/backend/kernels/qsa_indexer.cu",
    "models/qwen4/crates/backend/kernels/qsa_ops.cu",
    "models/qwen4/crates/backend/kernels/requantize.cu",
    "models/qwen4/crates/backend/kernels/sampler.cu",
    "models/qwen4/crates/backend/kernels/vision_ops.cu",
    "models/qwen4/crates/backend/shaders/dflash2_ops.metal",
    "models/qwen4/crates/backend/shaders/gdn_ops.metal",
    "models/qwen4/crates/backend/shaders/hc_ops.metal",
    "models/qwen4/crates/backend/shaders/moe_ops.metal",
    "models/qwen4/crates/backend/shaders/mtp_ops.metal",
    "models/qwen4/crates/backend/shaders/mxfp_nax.metal",
    "models/qwen4/crates/backend/shaders/ple_and_sample.metal",
    "models/qwen4/crates/backend/shaders/qmv_affine.metal",
    "models/qwen4/crates/backend/shaders/qsa_indexer.metal",
    "models/qwen4/crates/backend/shaders/qsa_ops.metal",
    "models/qwen4/crates/backend/shaders/requantize.metal",
    "models/qwen4/crates/backend/shaders/sampler.metal",
    "models/qwen4/crates/backend/shaders/vision_ops.metal",
    "models/unlimited-svg/crates/engine/cuda/attn_ops.cu",
    "models/unlimited-svg/crates/engine/cuda/dense_ops.cu",
    "models/unlimited-svg/crates/engine/cuda/moe_ops.cu",
    "models/unlimited-svg/crates/engine/cuda/sampler.cu",
    "models/unlimited-svg/crates/engine/cuda/vision_ops.cu",
    "models/unlimited-svg/crates/engine/shaders/attn_ops.metal",
    "models/unlimited-svg/crates/engine/shaders/dense_ops.metal",
    "models/unlimited-svg/crates/engine/shaders/moe_ops.metal",
    "models/unlimited-svg/crates/engine/shaders/sampler.metal",
    "models/unlimited-svg/crates/engine/shaders/vision_ops.metal",
    "models/voxcpm/crates/engine/cuda/attention_ops.cu",
    "models/voxcpm/crates/engine/cuda/audio_vae_ops.cu",
    "models/voxcpm/crates/engine/cuda/dense_ops.cu",
    "models/voxcpm/crates/engine/shaders/attention_ops.metal",
    "models/voxcpm/crates/engine/shaders/audio_vae_ops.metal",
    "models/voxcpm/crates/engine/shaders/dense_ops.metal",
    "models/wan/crates/engine/cuda/wan_kernels.cu",
    "models/wan/crates/engine/shaders/wan_kernels.metal",
}

actual = {
    p.as_posix()
    for p in pathlib.Path("models").rglob("*")
    if p.is_file() and p.suffix in (".cu", ".cuh", ".metal")
}
unlisted = sorted(actual - ALLOWLIST)
if unlisted:
    print(
        "Model-Private Shader Ratchet violation: new `.cu`/`.cuh`/`.metal` files are forbidden "
        "under `models/`. Place reusable kernels in `crates/ops` instead:",
        file=sys.stderr,
    )
    for f in unlisted:
        print(f"  + {f}", file=sys.stderr)
    sys.exit(1)

stale = sorted(ALLOWLIST - actual)
if stale:
    print(
        f"Model-Private Shader Ratchet notice: {len(stale)} allowlisted shader file(s) were "
        "removed; tighten CHECK_MODEL_SHADER_RATCHET_PY in Makefile:",
        file=sys.stderr,
    )
    for f in stale:
        print(f"  - {f}", file=sys.stderr)

print(
    f"Model-Private Shader Ratchet gate OK: {len(actual)}/{len(ALLOWLIST)} legacy shader files "
    "under models/ (0 unlisted)"
)
endef
export CHECK_MODEL_SHADER_RATCHET_PY

check-model-shader-ratchet:
	@python3 -c "$$CHECK_MODEL_SHADER_RATCHET_PY"

# Reject unvalidated String `weight_map` / `rfilename` definitions or untyped `serde_json::Value`
# reads of `weight_map` outside `tensa-core` (`clade:RFC-159`).
define CHECK_HUB_SAFETY_PY
import pathlib, re, sys

pat_field = re.compile(
    r"\b(weight_map\s*:\s*[^\n]*(?:Map|HashMap|BTreeMap)<[^>\n]*,\s*String>|rfilename\s*:\s*String\b)"
)
pat_val = re.compile(r'\.get\(\s*"weight_map"\s*\)')
violations = []
for root in ("crates", "models", "apps"):
    for p in pathlib.Path(root).rglob("*.rs"):
        s = p.as_posix()
        if s == "crates/core/src/names.rs" or "/tests/" in s or s.endswith("_test.rs"):
            continue
        lines = p.read_text().splitlines()
        in_cfg_test = False
        for i, line in enumerate(lines, 1):
            if line.strip().startswith("#[cfg(test)]"):
                in_cfg_test = True
            if in_cfg_test:
                continue
            if pat_field.search(line) or pat_val.search(line):
                violations.append(f"{s}:{i}: {line.strip()}")

if violations:
    print(
        "RFC-159 path validation violation (use tensa_core::ShardIndex / RepoPath):",
        file=sys.stderr,
    )
    print("\n".join(violations), file=sys.stderr)
    sys.exit(1)

print("Hub path-safety gate OK: zero unvalidated weight_map/rfilename definitions")
endef
export CHECK_HUB_SAFETY_PY

check-hub-safety:
	@python3 -c "$$CHECK_HUB_SAFETY_PY"

check-lifecycle: check-boundaries-static
	@cargo test -p tensa --test lifecycle_closure -- --test-threads=1

# Run repo-wide static CUDA hygiene (all platforms) + zero-GPU offline NVRTC compilation
# across every workspace CUDA kernel bundle (requires libnvrtc; skips gracefully on macOS unless
# TENSA_REQUIRE_NVRTC=1 is set).
check-cuda-nvrtc:
	@cargo test -p tensa-ops --features cuda --test cuda_source_hygiene
	@cargo test -p tensa-ops --features cuda --test cuda_nvrtc_offline_compile -- --nocapture

define PUBLISH_CRATES_PY
import datetime
import email.utils
import json
import os
import re
import subprocess
import sys
import time
import tomllib
import urllib.request
from pathlib import Path

# Publish all 48 public tensa crates in strict topological order
# (`clade:RFC-157`, `clade:RFC-159`, `clade:DES-566`, `clade:DES-575`, `clade:RFC-171`).
crates = [
    # Foundation & core compute
    "tensa-cpu-kernels", "tensa-core", "tensa-hub", "tensa-metal-build", "tensa-pocketpy-sys", "tensa-cpu", "tensa-cuda",
    "tensa-metal", "tensa-guidance", "tensa-runtime", "tensa-ops", "tensa-model-kit",
    # Tensor, data, autograd, training, scripting, facade, pure-host server & Studio UI
    "tensa-tensor", "tensa-data", "tensa-autograd", "tensa-nn", "tensa-graph",
    "tensa-optim", "tensa-dist", "tensa-import", "tensa-audio-train", "tensa-vision-train",
    "tensa-lm-train", "tensa-script", "tensa", "tensa-server", "tensa-studio",
    # Shared model backbones & isolated FFI wrappers
    "tensa-qwen3", "tensa-qwen3-asr",
    "tensa-qwen4-backend", "tensa-gemma4-backbone", "tensa-voxcpm-au-timepitch",
    # Consolidated tensa-* model family engines
    "tensa-qwen4", "tensa-gemma4", "tensa-inkling2", "tensa-nemotron", "tensa-strands-decider", "tensa-embedding-gemma2",
    "tensa-fish-realtime", "tensa-llada3-live", "tensa-mla-lm", "tensa-cohere-asr", "tensa-voxcpm", "tensa-index-tts",
    "tensa-cosyvoice3", "tensa-f5-tts", "tensa-ace-music", "tensa-groova", "tensa-ltx", "tensa-wan", "tensa-movieroll", "tensa-flux-schnell", "tensa-z-image",
    "tensa-unlimited-svg",
    # Opt-in built-in server adapters & detectors (default = [])
    "tensa-server-builtins",
]

def parse_ver(s: str) -> tuple[int, int, int]:
    base = s.split("-", 1)[0].split("+", 1)[0]
    parts = [int(p) for p in base.split(".")]
    while len(parts) < 3:
        parts.append(0)
    return parts[0], parts[1], parts[2]

def caret_matches(req: str, ver: str) -> bool:
    req = req.strip()
    if req.startswith("^"):
        req = req[1:]
    if any(op in req for op in (",", "<", ">", "=", "~", "*")):
        return True
    r = [int(p) for p in req.split(".")]
    v = parse_ver(ver)
    r_pad = (r + [0, 0, 0])[:3]
    if v < tuple(r_pad):
        return False
    if r[0] > 0:
        return v[0] == r[0]
    if len(r) >= 2 and r[1] > 0:
        return v[0] == 0 and v[1] == r[1]
    if len(r) >= 3:
        return v == tuple(r_pad)
    return v[0] == 0 and v[1] == 0

metadata = json.loads(subprocess.check_output(
    ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"]
))
packages = {p["name"]: p for p in metadata["packages"]}
versions = {}
for crate in crates:
    if crate not in packages or crate in versions:
        sys.exit(f"Unknown or duplicate release crate: {crate}")
    pkg = packages[crate]
    manifest = Path(pkg["manifest_path"])
    root = manifest.parent
    manifest_toml = tomllib.loads(manifest.read_text())
    pkg_ver = manifest_toml.get("package", {}).get("version")
    if not isinstance(pkg_ver, str):
        sys.exit(
            f"{crate}: published crates must declare an explicit `version = \"X.Y.Z\"` "
            f"(not `version.workspace = true`, clade:RFC-171)"
        )
    if pkg["publish"] is not None and "crates-io" not in pkg["publish"]:
        sys.exit(f"{crate}: publishing to crates.io is disabled")
    for key in ("description", "repository", "readme"):
        if not pkg[key]:
            sys.exit(f"{crate}: missing {key}")
    if not (root / pkg["readme"]).is_file():
        sys.exit(f"{crate}: missing readme file")
    if not pkg["license"] and not (pkg["license_file"] and (root / pkg["license_file"]).is_file()):
        sys.exit(f"{crate}: missing license or license file")
    if len(pkg["keywords"]) > 5 or len(pkg["categories"]) > 5:
        sys.exit(f"{crate}: max 5 keywords and 5 categories")
    # Cargo retains versioned dev-dependencies in the packaged manifest and lockfile.
    for dep in pkg["dependencies"]:
        if not dep.get("path") or (dep["kind"] == "dev" and dep["req"] == "*"):
            continue
        name = dep["name"]
        if name not in versions:
            sys.exit(f"{crate}: publish {name} first")
        if dep["req"] == "*":
            sys.exit(f"{crate}: missing registry version for {name}")
        if not caret_matches(dep["req"], versions[name]):
            sys.exit(
                f"{crate}: dependency `{name} = \"{dep['req']}\"` is not SemVer-compatible "
                f"with workspace version {versions[name]}"
            )
    versions[crate] = pkg["version"]

# Validate release-plz.toml aligns with workspace members (clade:RFC-171).
release_plz_path = Path("release-plz.toml")
if not release_plz_path.is_file():
    sys.exit("Missing release-plz.toml at workspace root (clade:RFC-171)")
rp_cfg = tomllib.loads(release_plz_path.read_text())
if rp_cfg.get("workspace", {}).get("features_always_increment_minor", False) is not False:
    sys.exit("release-plz.toml: [workspace].features_always_increment_minor must be false")
rp_pkgs = {p["name"]: p for p in rp_cfg.get("package", []) if "name" in p}
unpublished = sorted(set(packages) - set(crates))
for name in unpublished:
    if rp_pkgs.get(name, {}).get("release") is not False:
        sys.exit(f"release-plz.toml: unpublished crate `{name}` must set `release = false`")

print(
    f"crates.io metadata, independent SemVer, release-plz.toml, and publish order OK "
    f"for {len(crates)} crates ({len(unpublished)} unpublished excluded)"
)
if sys.argv[1:] != ["--publish"]:
    sys.exit(0)

dry = os.environ.get("DRY_RUN", "").lower()
if dry not in ("", "0", "false", "no", "1", "true", "yes"):
    sys.exit("Expected DRY_RUN=1 or DRY_RUN=0")
if dry in ("1", "true", "yes"):
    # A single invocation lets Cargo stage unpublished siblings in its temporary registry.
    args = [arg for crate in crates for arg in ("-p", crate)]
    subprocess.run(["cargo", "package", "--locked", "--no-verify", *args], check=True)
    for crate, version in versions.items():
        archive = Path(metadata["target_directory"]) / "package" / f"{crate}-{version}.crate"
        size = archive.stat().st_size
        print(f"{crate}@{version}: {size} bytes")
        if size >= 10 * 1024 * 1024:
            sys.exit(f"{archive} exceeds the crates.io size limit")
    sys.exit(0)

def is_published(crate: str, version: str) -> bool:
    req = urllib.request.Request(
        f"https://crates.io/api/v1/crates/{crate}/{version}",
        headers={"User-Agent": "tensa-publish-crates"},
    )
    try:
        return urllib.request.urlopen(req, timeout=15).status == 200
    except Exception:
        return False

published_count = 0
skipped_count = 0
for crate, version in versions.items():
    if is_published(crate, version):
        print(f"SKIP {crate}@{version} (already on crates.io)", flush=True)
        skipped_count += 1
        continue
    attempt = 0
    while True:
        attempt += 1
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        cmd = ["cargo", "publish", "-p", crate, "--locked", "--no-verify"]
        print(f"[{ts}] Publishing {crate}@{version} (attempt {attempt})...", flush=True)
        p = subprocess.run(cmd, capture_output=True, text=True)
        out = (p.stdout or "") + "\n" + (p.stderr or "")
        if p.returncode == 0 or "already exists" in out:
            print(f"OK {crate}@{version}", flush=True)
            published_count += 1
            break
        m = re.search(
            r"try again after ([A-Za-z]{3}, [0-9]{2} [A-Za-z]{3} [0-9]{4} [0-9:]{8} GMT)",
            out,
        )
        if m:
            dt = email.utils.parsedate_to_datetime(m.group(1))
            wait_s = max(
                15,
                int((dt - datetime.datetime.now(datetime.timezone.utc)).total_seconds()) + 10,
            )
            print(
                f"429 rate-limited for {crate}; sleeping {wait_s}s until after {m.group(1)}...",
                flush=True,
            )
            time.sleep(wait_s)
        elif "429" in out or "Too Many Requests" in out:
            wait_s = min(630, 60 * attempt)
            print(f"429 rate-limited for {crate}; backoff sleeping {wait_s}s...", flush=True)
            time.sleep(wait_s)
        elif (
            "failed to select a version" in out
            or "no matching package" in out
            or "failed to get" in out
        ) and attempt <= 8:
            wait_s = min(90, 20 * attempt)
            print(f"Waiting {wait_s}s for crates.io index propagation before {crate}...", flush=True)
            time.sleep(wait_s)
        else:
            print(out, file=sys.stderr, flush=True)
            sys.exit(1)
    for _ in range(18):
        if is_published(crate, version):
            break
        time.sleep(5)

print(
    f"Done: {published_count} published, {skipped_count} skipped (unchanged), {len(crates)} total.",
    flush=True,
)
endef
export PUBLISH_CRATES_PY

check-crate-metadata:
	@python3 -c "$$PUBLISH_CRATES_PY"

# Preview incremental per-crate version bumps and SemVer checks locally (clade:RFC-171).
release-plan:
	@command -v release-plz >/dev/null 2>&1 || { echo "release-plz not installed: run 'cargo install --locked release-plz'" >&2; exit 1; }
	@release-plz update --dry-run

# Run cargo-semver-checks against crates.io for Tier-1/facade crates (or CRATE=<name>).
semver-check:
	@command -v cargo-semver-checks >/dev/null 2>&1 || { echo "cargo-semver-checks not installed: run 'cargo install --locked cargo-semver-checks'" >&2; exit 1; }
	@cargo semver-checks check-release $(if $(CRATE),-p $(CRATE),-p tensa-core -p tensa-hub -p tensa-runtime -p tensa-server -p tensa)

# Publish locally with idempotency, index propagation waits and RFC2822 backoff.
# Pass DRY_RUN=1 to package the entire graph and check sizes without uploading.
publish-crates:
	@DRY_RUN="$(DRY_RUN)" python3 -u -c "$$PUBLISH_CRATES_PY" --publish

release:
	@cargo release tag --execute
	@git cliff -o CHANGELOG.md
	@git commit -a -n -m "Update CHANGELOG.md" || true
	@git push origin master
	@cargo release push --execute

update-submodule:
	@git submodule update --init --recursive --remote

cosyvoice3-convert:
	@python3 models/cosyvoice3/scripts/convert_weights.py \
		--src "$(COSYVOICE3_SRC)" \
		--out "$(COSYVOICE3_OUT)" \
		--variant "$(or $(COSYVOICE3_VARIANT),rl)" \
		--dtype "$(or $(COSYVOICE3_DTYPE),bfloat16)" \
		--quant "$(or $(COSYVOICE3_QUANT),none)"

cosyvoice3-golden-synthetic:
	@python3 models/cosyvoice3/scripts/convert_weights.py --verify-schema && \
	python3 models/cosyvoice3/scripts/convert_weights.py \
		--export-synthetic-golden "$(or $(COSYVOICE3_GOLDEN_OUT),target/cosyvoice3-golden)"

bench-llada3-live:
	cargo run --release -p tensa-llada3-live --example llada3_live_bench

.PHONY: build bench-quant bench-ops bench-kernels bench-decode bench-mtp bench-inkling2 bench-nemotron bench-llada3-live golden-check golden-record web-install web-dev web-build build-cli install package-release package-release-linux-cuda package-release-linux-arm64-cuda serve cuda-kernels-check cuda-sync cuda-test cuda-bench-kernels cuda-golden-check cuda-golden-record check fmt lint test audit ci doc-backend check-agent-sync check-hub-safety check-model-shader-ratchet check-boundaries-static check-lifecycle check-cuda-nvrtc check-crate-metadata release-plan semver-check publish-crates release update-submodule cosyvoice3-convert cosyvoice3-golden-synthetic
