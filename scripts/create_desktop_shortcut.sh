#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_PATH="${1:-$ROOT/LWhis Dictation.app}"
DEST_PATH="${2:-$HOME/Desktop/LWhis Dictation.app}"

usage() {
  cat <<'TXT'
Usage: scripts/create_desktop_shortcut.sh [APP_PATH] [DEST_PATH]

Create a Desktop shortcut to the built LWhis Dictation app bundle.
The default destination is "$HOME/Desktop/LWhis Dictation.app".
TXT
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ ! -d "$APP_PATH" ]]; then
  echo "App bundle not found: $APP_PATH" >&2
  echo "Build it first with scripts/build_app.sh." >&2
  exit 1
fi

mkdir -p "$(dirname "$DEST_PATH")"

if [[ -L "$DEST_PATH" ]]; then
  current_target="$(readlink "$DEST_PATH")"
  if [[ "$current_target" == "$APP_PATH" ]]; then
    echo "Desktop shortcut already exists: $DEST_PATH -> $APP_PATH"
    exit 0
  fi
  echo "Refusing to replace existing symlink: $DEST_PATH -> $current_target" >&2
  exit 1
fi

if [[ -e "$DEST_PATH" ]]; then
  echo "Refusing to replace existing file or folder: $DEST_PATH" >&2
  exit 1
fi

ln -s "$APP_PATH" "$DEST_PATH"
echo "Created desktop shortcut: $DEST_PATH -> $APP_PATH"
