#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMMON_ROOT="${LWHIS_COMMON_ROOT:-$ROOT}"
CHECK_ONLY=0

case "${1:-}" in
  --check) CHECK_ONLY=1 ;;
  "") ;;
  *) echo "Usage: scripts/bootstrap_macos.sh [--check]" >&2; exit 2 ;;
esac
if [[ $# -gt 1 ]]; then
  echo "Usage: scripts/bootstrap_macos.sh [--check]" >&2
  exit 2
fi

cd "$ROOT"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "LWhis Dictation currently supports macOS only." >&2
  exit 1
fi

if [[ "$(uname -m)" != "arm64" ]]; then
  echo "LWhis Dictation currently expects Apple Silicon (arm64)." >&2
  exit 1
fi

if ! xcode-select -p >/dev/null 2>&1 || ! xcrun --find clang >/dev/null 2>&1; then
  cat >&2 <<'TXT'
Xcode Command Line Tools are required for the native launcher build.

Run:
  xcode-select --install

Wait for installation to finish, then rerun Install.command or scripts/setup_local_app.sh.
TXT
  exit 1
fi

PYTHON_BIN="$("$ROOT/scripts/python312.sh")"
"$PYTHON_BIN" - <<'PY'
from pathlib import Path
import platform
import sys
import sysconfig

if platform.machine() != "arm64":
    raise SystemExit("Python must run natively on Apple Silicon, not under Rosetta.")
if not (Path(sys.base_prefix) / "Python").is_file() or not (Path(sysconfig.get_path("include")) / "Python.h").is_file():
    raise SystemExit("A framework build of Python 3.12 with headers is required. Use: brew install python@3.12")
PY

if [[ ! -f "$COMMON_ROOT/lwhis_common/asr_audio_filter.py" ]]; then
  echo "Missing shared package: $COMMON_ROOT" >&2
  echo "Place lwhis_common in this Dictation/ASR server repo, or set LWHIS_COMMON_ROOT." >&2
  exit 1
fi

if [[ -d venv ]]; then
  if ! venv/bin/python -c 'import platform, sys; raise SystemExit(sys.version_info[:2] != (3, 12) or platform.machine() != "arm64")' >/dev/null 2>&1; then
    echo "Existing venv is not a working native Python 3.12 environment." >&2
    echo "Quit LWhis apps and ASR, move venv aside, then rerun setup to rebuild it." >&2
    exit 1
  fi
fi

echo "Prerequisites: OK ($PYTHON_BIN)"
if [[ "$CHECK_ONLY" -eq 1 ]]; then
  echo "Check only: no downloads, environment changes, build, or launch."
  exit 0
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
