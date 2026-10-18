#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$("$ROOT/scripts/python312.sh")"
exec "$PYTHON" "$ROOT/tools/audit_public_source.py" --root "$ROOT"
