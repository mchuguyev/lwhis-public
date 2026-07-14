#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
APP="$DIR/LWhis Dictation.app"

if [[ ! -d "$APP" ]]; then
  "$DIR/scripts/build_app.sh"
fi

exec /usr/bin/open -W -g -j "$APP"
