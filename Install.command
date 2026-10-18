#!/bin/bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT" || exit 1

scripts/setup_local_app.sh "$@"
status=$?
if [[ "$status" -ne 0 ]]; then
  printf '\nSetup stopped (exit %s). See the message above and docs/SETUP.md.\n' "$status" >&2
fi
if [[ -t 0 ]]; then
  read -r -p "Press Enter to close this installer window. " || true
fi
exit "$status"
