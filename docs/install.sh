#!/bin/sh
# tensa one-line installer — https://tyrchen.github.io/tensa/install.sh
#
# Installs the prebuilt `tensa` single binary (with embedded 10-tab Tensa Studio UI)
# from GitHub Releases for:
#   - macOS Apple Silicon (aarch64-apple-darwin, native Metal 2/3/4 NAX)
#   - Linux x86_64        (x86_64-unknown-linux-gnu-cuda, native CUDA SM80+ Tensor Cores)
#   - Linux aarch64       (aarch64-unknown-linux-gnu-cuda, Grace / DGX Spark CUDA)
#
# Usage:
#   curl -fsSL https://tyrchen.github.io/tensa/install.sh | sh
#   curl -fsSL https://tyrchen.github.io/tensa/install.sh | TENSA_VERSION=v2027.1.0 sh
#   curl -fsSL https://tyrchen.github.io/tensa/install.sh | TENSA_INSTALL_DIR=/usr/local/bin sh

set -eu

REPO="${TENSA_GITHUB_REPO:-tyrchen/tensa}"
VERSION="${TENSA_VERSION:-}"
INSTALL_DIR="${TENSA_INSTALL_DIR:-}"

say() {
  printf '%s\n' "$*"
}

warn() {
  printf 'warning: %s\n' "$*" >&2
}

err() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    err "required command '$1' not found; please install it and retry"
  fi
}

detect_target() {
  os="$(uname -s)"
  arch="$(uname -m)"

  case "$os" in
    Darwin)
      case "$arch" in
        arm64|aarch64)
          printf '%s' "aarch64-apple-darwin"
          ;;
        x86_64)
          err "macOS x86_64 is not supported; tensa requires Apple Silicon (arm64) with Metal"
          ;;
        *)
          err "unsupported macOS architecture: $arch"
          ;;
      esac
      ;;
    Linux)
      case "$arch" in
        x86_64|amd64)
          printf '%s' "x86_64-unknown-linux-gnu-cuda"
          ;;
        aarch64|arm64)
          printf '%s' "aarch64-unknown-linux-gnu-cuda"
          ;;
        *)
          err "unsupported Linux architecture: $arch"
          ;;
      esac
      ;;
    *)
      err "unsupported operating system: $os (supported: macOS Apple Silicon, Linux x86_64/aarch64 CUDA)"
      ;;
  esac
}

resolve_version() {
  if [ -n "$VERSION" ]; then
    case "$VERSION" in
      v*) printf '%s' "$VERSION" ;;
      *)  printf 'v%s' "$VERSION" ;;
    esac
    return
  fi

  # Resolve latest tag via GitHub redirect first (avoids unauthenticated API rate limits).
  effective_url="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest" 2>/dev/null || true)"
  case "$effective_url" in
    */releases/tag/v*)
      printf '%s' "${effective_url##*/releases/tag/}"
      return
      ;;
  esac

  # Fallback to GitHub Releases JSON API.
  api_tag="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" \
    | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
    | head -n 1)"
  if [ -z "$api_tag" ]; then
    err "failed to determine latest release tag from https://github.com/${REPO}/releases"
  fi
  printf '%s' "$api_tag"
}

sha256_file() {
  file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$file" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$file" | awk '{print $1}'
  else
    err "neither sha256sum nor shasum found; cannot verify download integrity"
  fi
}

check_cuda_runtime() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    warn "nvidia-smi not found on PATH; tensa Linux builds require an NVIDIA driver + libnvrtc.so at runtime"
    return
  fi
  if command -v ldconfig >/dev/null 2>&1; then
    if ! ldconfig -p 2>/dev/null | grep -q 'libnvrtc\.so'; then
      warn "libnvrtc.so not found in ldconfig cache; install cuda-nvrtc (or ensure libnvrtc.so is on LD_LIBRARY_PATH) before running GPU inference"
    fi
  fi
}

main() {
  need_cmd curl
  need_cmd tar
  need_cmd mktemp

  target="$(detect_target)"
  tag="$(resolve_version)"

  if [ -z "$INSTALL_DIR" ]; then
    if [ "$(id -u)" -eq 0 ]; then
      INSTALL_DIR="/usr/local/bin"
    elif [ -n "${XDG_BIN_HOME:-}" ]; then
      INSTALL_DIR="$XDG_BIN_HOME"
    else
      INSTALL_DIR="${HOME}/.local/bin"
    fi
  fi

  pkg="tensa-${tag}-${target}"
  archive="${pkg}.tar.gz"
  base_url="https://github.com/${REPO}/releases/download/${tag}"
  archive_url="${base_url}/${archive}"
  sha_url="${base_url}/${archive}.sha256"

  tmpdir="$(mktemp -d)"
  trap 'rm -rf "$tmpdir"' EXIT INT TERM

  say "Installing tensa ${tag} (${target})..."
  say "  Download: ${archive_url}"

  if ! curl -fL --progress-bar "$archive_url" -o "${tmpdir}/${archive}"; then
    err "failed to download ${archive_url} (verify that release ${tag} includes target ${target})"
  fi

  if ! curl -fsSL "$sha_url" -o "${tmpdir}/${archive}.sha256"; then
    err "failed to download checksum ${sha_url}"
  fi

  expected_sha="$(awk '{print $1}' "${tmpdir}/${archive}.sha256" | head -n 1)"
  actual_sha="$(sha256_file "${tmpdir}/${archive}")"
  if [ -z "$expected_sha" ] || [ "$expected_sha" != "$actual_sha" ]; then
    err "SHA-256 mismatch for ${archive}: expected ${expected_sha:-<empty>}, got ${actual_sha}"
  fi
  say "  Verified SHA-256: ${actual_sha}"

  tar -xzf "${tmpdir}/${archive}" -C "$tmpdir"
  bin_src="${tmpdir}/${pkg}/tensa"
  if [ ! -f "$bin_src" ]; then
    err "archive ${archive} did not contain expected binary ${pkg}/tensa"
  fi

  mkdir -p "$INSTALL_DIR"
  tmp_dst="${INSTALL_DIR}/.tensa.tmp.$$"
  cp "$bin_src" "$tmp_dst"
  chmod 755 "$tmp_dst"
  mv -f "$tmp_dst" "${INSTALL_DIR}/tensa"

  case "$target" in
    *-linux-gnu-cuda)
      check_cuda_runtime
      ;;
  esac

  installed_ver="$("${INSTALL_DIR}/tensa" --version 2>/dev/null || printf 'tensa %s' "$tag")"
  say ""
  say "Installed ${installed_ver} -> ${INSTALL_DIR}/tensa"

  case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
      say ""
      say "Add ${INSTALL_DIR} to your PATH:"
      say "  export PATH=\"${INSTALL_DIR}:\$PATH\""
      ;;
  esac

  say ""
  say "Quick start:"
  say "  tensa hardware        # Inspect Apple Metal / NVIDIA CUDA GPU"
  say "  tensa serve --open    # Start unified API + embedded 9-tab Studio UI"
}

main "$@"
