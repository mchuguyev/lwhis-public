#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

is_python312() {
  "$1" -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 12))' >/dev/null 2>&1
}

if [[ -n "${PYTHON_BIN:-}" ]]; then
  if resolved="$(command -v "$PYTHON_BIN")" && is_python312 "$resolved"; then
    printf '%s\n' "$resolved"
    exit 0
  fi
  echo "PYTHON_BIN must point to a working Python 3.12: $PYTHON_BIN" >&2
  exit 1
fi

# Finder launches may not include Homebrew in PATH.
for candidate in \
  "$ROOT/venv/bin/python" \
  "$(command -v python3.12 || true)" \
  /opt/homebrew/bin/python3.12 \
  /opt/homebrew/opt/python@3.12/bin/python3.12 \
  /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 \
  /usr/local/bin/python3.12 \
  "$(command -v python3 || true)"; do
  if [[ -n "$candidate" && -x "$candidate" ]] && is_python312 "$candidate"; then
    printf '%s\n' "$candidate"
    exit 0
  fi
done

cat >&2 <<'TXT'
Python 3.12 was not found.
If Homebrew is installed, run:
  brew install python@3.12
Homebrew installation: https://brew.sh/
Then rerun Install.command or scripts/setup_local_app.sh.
For a custom installation, set PYTHON_BIN=/absolute/path/to/python3.12.
TXT
exit 1
