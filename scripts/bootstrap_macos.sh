#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
COMMON_ROOT="${LWHIS_COMMON_ROOT:-$ROOT}"

cd "$ROOT"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "LWhis Dictation currently supports macOS only." >&2
  exit 1
fi

if [[ "$(uname -m)" != "arm64" ]]; then
  echo "LWhis Dictation currently expects Apple Silicon (arm64)." >&2
  exit 1
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  cat >&2 <<TXT
Python 3.12 was not found as "$PYTHON_BIN".

Install Python 3.12 first, then rerun this script.
You can also pass PYTHON_BIN=/path/to/python3.12 if it is installed elsewhere.
TXT
  exit 1
fi

if ! "$PYTHON_BIN" - <<'PY'
import sys

raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)
PY
then
  actual="$("$PYTHON_BIN" --version 2>&1 || true)"
  echo "Expected Python 3.12, got: $actual" >&2
  exit 1
fi

if ! xcode-select -p >/dev/null 2>&1; then
  cat >&2 <<'TXT'
Xcode Command Line Tools are required for the native launcher build.

Run:
  xcode-select --install

Then rerun scripts/bootstrap_macos.sh.
TXT
  exit 1
fi

if [[ ! -f "$COMMON_ROOT/lwhis_common/asr_audio_filter.py" ]]; then
  echo "Missing shared package: $COMMON_ROOT" >&2
  echo "Place lwhis_common in this Dictation/ASR server repo, or set LWHIS_COMMON_ROOT." >&2
  exit 1
fi

if [[ ! -d venv ]]; then
  "$PYTHON_BIN" "$ROOT/tools/check_update_idle.py"
  "$PYTHON_BIN" -m venv venv
fi

"$PYTHON_BIN" "$ROOT/tools/check_update_idle.py"
venv/bin/python -m pip install --upgrade "pip==26.1.2"
venv/bin/python -m pip install -r requirements.txt
venv/bin/python -m pip install --no-deps --no-build-isolation --editable "$COMMON_ROOT"

LWHIS_COMMON_ROOT="$COMMON_ROOT" venv/bin/python - <<'PY'
import importlib

for module in ("asr_audio_filter", "lwhis_common.asr_audio_filter", "numpy", "scipy", "sounddevice", "rumps", "mlx", "huggingface_hub", "PIL"):
    importlib.import_module(module)
print("Python dependency smoke: OK")
PY

cat <<'TXT'

Manual macOS steps:
1. Build the app with scripts/build_app.sh.
2. Launch "LWhis Dictation.app".
3. Grant Microphone permission when macOS asks.
4. Grant Accessibility permission if paste does not work, then restart the app.

Distribution note:
This repository is source-first. The generated "LWhis Dictation.app" bundle is
built locally and is intentionally not committed.

Bootstrap complete.
TXT
