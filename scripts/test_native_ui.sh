#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LAUNCHER="$ROOT/LWhis Dictation.app/Contents/Helpers/LWhis Dictation Restart.app/Contents/MacOS/LWhis Dictation Restart"
if [[ ! -x "$LAUNCHER" ]]; then
  echo "Build Dictation while the apps are stopped before running native UI tests." >&2
  exit 1
fi
export LWHIS_NATIVE_UI_TESTS=1
exec "$LAUNCHER" -m unittest tests.test_dictation_native_feedback "$@"
