#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

fail() {
  echo "public audit failed: $*" >&2
  exit 1
}

if git ls-files 'LWhis.app/**' 'LWhis Dictation.app/**' | grep -q .; then
  fail "generated app bundle is tracked"
fi

if git ls-files | grep -E '(^|/)(settings(\..*)?\.json|.*\.wav|.*\.mp3|.*\.m4a|.*\.flac|lwhis\.log|audio_duck_state\.json)$' >/dev/null; then
  fail "local runtime file is tracked"
fi

if git grep -n '/Users/Mikhail_Chuguev\|~/epam/SB\|EPAM\|Second Brain\|hf_[A-Za-z0-9_]\{10,\}' -- . ':!scripts/audit_public_repo.sh'; then
  fail "private path or token-like value found"
fi

if ! python3 - <<'PY'
import pathlib
import subprocess
import sys

bad = []
tracked = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
for relpath in tracked:
    path = pathlib.Path(relpath)
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, IsADirectoryError, FileNotFoundError):
        continue
    for lineno, line in enumerate(text.splitlines(), start=1):
        if any("\u0400" <= char <= "\u04ff" for char in line):
            bad.append(f"{relpath}:{lineno}:{line}")

if bad:
    print("\n".join(bad))
    sys.exit(1)
PY
then
  fail "Cyrillic text found in tracked files"
fi

echo "Public repository audit: OK"
