#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
INSTALL_DIR="${BRAINRUST_BIN_DIR:-$HOME/.local/bin}"
BIN_PATH="$INSTALL_DIR/brainrust"

LOCAL_ONLY=false
SKIP_MODELS=false
NO_SERVICE=false
HEADLESS=false
PORT=8765

for arg in "$@"; do
  case "$arg" in
    --local-only) LOCAL_ONLY=true ;;
    --skip-models) SKIP_MODELS=true ;;
    --no-service) NO_SERVICE=true ;;
    --headless) HEADLESS=true ;;
    --port=*) PORT="${arg#--port=}" ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done

export PATH="$HOME/.cargo/bin:$PATH"

RELEASE_BIN="$REPO_ROOT/target/release/brainrust"
if [[ ! -x "$RELEASE_BIN" ]]; then
  echo "==> Building BrainRust release binary..."
  (cd "$REPO_ROOT" && cargo build --release --bin brainrust)
fi

mkdir -p "$INSTALL_DIR"
cp "$RELEASE_BIN" "$BIN_PATH"
chmod +x "$BIN_PATH"
echo "==> Installed $BIN_PATH"

SETUP_ARGS=("setup" "--port" "$PORT" "--install-clients")
if [[ "$LOCAL_ONLY" == false ]]; then SETUP_ARGS+=("--lan"); fi
if [[ "$NO_SERVICE" == false ]]; then SETUP_ARGS+=("--service"); fi
if [[ "$SKIP_MODELS" == true ]]; then SETUP_ARGS+=("--skip-models"); fi
if [[ "$HEADLESS" == true ]]; then SETUP_ARGS+=("--headless"); fi

echo "==> Running: $BIN_PATH ${SETUP_ARGS[*]}"
"$BIN_PATH" "${SETUP_ARGS[@]}"

echo ""
echo "BrainRust setup complete!"
echo "Make sure $INSTALL_DIR is in your PATH."
