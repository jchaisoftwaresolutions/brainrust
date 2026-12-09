#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
INSTALL_DIR="${BRAINRUST_BIN_DIR:-$HOME/.local/bin}"
BIN_PATH="$INSTALL_DIR/brainrust"
REPO_SLUG="jchaisoftwaresolutions/brainrust"
MIN_RUST_MINOR=89

LOCAL_ONLY=false
SKIP_MODELS=false
NO_SERVICE=false
HEADLESS=false
FROM_SOURCE=false
NON_INTERACTIVE=false
PORT=8765

for arg in "$@"; do
  case "$arg" in
    --local-only) LOCAL_ONLY=true ;;
    --skip-models) SKIP_MODELS=true ;;
    --no-service) NO_SERVICE=true ;;
    --headless) HEADLESS=true ;;
    --from-source) FROM_SOURCE=true ;;
    --non-interactive) NON_INTERACTIVE=true ;;
    --port=*) PORT="${arg#--port=}" ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done

export PATH="$HOME/.cargo/bin:$PATH"

rust_meets_msrv() {
  command -v rustc >/dev/null 2>&1 || return 1
  local ver major minor
  ver="$(rustc --version | awk '{print $2}')"
  major="${ver%%.*}"
  minor="${ver#*.}"
  minor="${minor%%.*}"
  [[ -n "$major" && -n "$minor" ]] || return 1
  if (( major > 1 )); then return 0; fi
  (( major == 1 && minor >= MIN_RUST_MINOR ))
}

detect_release_asset() {
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"
  case "${os}:${arch}" in
    Linux:x86_64|Linux:amd64) echo "brainrust-linux-x86_64" ;;
    Darwin:arm64|Darwin:aarch64) echo "brainrust-macos-arm64" ;;
    Darwin:x86_64) echo "brainrust-macos-x86_64" ;;
    *) echo "" ;;
  esac
}

mkdir -p "$INSTALL_DIR"

DOWNLOADED=false
RELEASE_BIN="$REPO_ROOT/target/release/brainrust"

if [[ "$FROM_SOURCE" == false && ! -x "$RELEASE_BIN" ]]; then
  ASSET="$(detect_release_asset)"
  if [[ -n "$ASSET" ]] && command -v curl >/dev/null 2>&1; then
    URL="https://github.com/${REPO_SLUG}/releases/latest/download/${ASSET}"
    echo "==> Checking for prebuilt binary (${ASSET})..."
    TMP_BIN="${BIN_PATH}.tmp"
    if curl -fsSL "$URL" -o "$TMP_BIN"; then
      mv "$TMP_BIN" "$BIN_PATH"
      chmod +x "$BIN_PATH"
      DOWNLOADED=true
      echo "==> Installed prebuilt $BIN_PATH"
    else
      rm -f "$TMP_BIN"
      echo "    Prebuilt binary not available yet; falling back to building from source."
    fi
  fi
fi

if [[ "$DOWNLOADED" == false ]]; then
  if [[ "$FROM_SOURCE" == false && -x "$RELEASE_BIN" ]]; then
    cp "$RELEASE_BIN" "$BIN_PATH"
    chmod +x "$BIN_PATH"
    echo "==> Installed existing $BIN_PATH"
  else
    if ! rust_meets_msrv; then
      echo ""
      echo "BrainRust requires Rust / Cargo >= 1.${MIN_RUST_MINOR} (for Cargo.lock v4 & crate MSRV)."
      echo "Note: running 'cargo update' only updates crate dependencies, NOT Cargo itself."
      if command -v rustup >/dev/null 2>&1; then
        echo "==> Updating toolchain via rustup..."
        rustup update stable
        rustup default stable
      elif command -v curl >/dev/null 2>&1; then
        echo "==> Installing current stable Rust via rustup..."
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
        export PATH="$HOME/.cargo/bin:$PATH"
      else
        echo "Please install Rust >= 1.${MIN_RUST_MINOR} from https://rustup.rs and re-run." >&2
        exit 1
      fi
      if ! rust_meets_msrv; then
        echo "Error: rustc is still older than 1.${MIN_RUST_MINOR} ($(rustc --version 2>/dev/null || echo 'missing'))." >&2
        echo "If your OS package manager installed an old distro cargo (e.g. /usr/bin/cargo), remove it or ensure \$HOME/.cargo/bin comes first in PATH." >&2
        exit 1
      fi
    fi

    echo "==> Building BrainRust release binary with $(cargo --version)..."
    (cd "$REPO_ROOT" && cargo build --release --bin brainrust)
    cp "$RELEASE_BIN" "$BIN_PATH"
    chmod +x "$BIN_PATH"
    echo "==> Installed $BIN_PATH"
  fi
fi

SETUP_ARGS=("setup" "--port" "$PORT" "--install-clients")
if [[ "$LOCAL_ONLY" == false ]]; then SETUP_ARGS+=("--lan"); fi
if [[ "$NO_SERVICE" == false ]]; then SETUP_ARGS+=("--service"); fi
if [[ "$SKIP_MODELS" == true ]]; then SETUP_ARGS+=("--skip-models"); fi
if [[ "$HEADLESS" == true ]]; then SETUP_ARGS+=("--headless"); fi
if [[ "$NON_INTERACTIVE" == true ]]; then SETUP_ARGS+=("--non-interactive"); fi

echo "==> Running: $BIN_PATH ${SETUP_ARGS[*]}"
"$BIN_PATH" "${SETUP_ARGS[@]}"

echo ""
echo "BrainRust setup complete!"
echo "Make sure $INSTALL_DIR is in your PATH."
