#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAUNCHER="$ROOT/tools/lwhis_launcher.c"
PYTHON="$ROOT/venv/bin/python"
PLISTBUDDY="/usr/libexec/PlistBuddy"
PLIST_TEMPLATE="$ROOT/packaging/macos/Info.plist"
APP_ICON_SOURCE="$ROOT/assets/appicon"

APP_SPECS=(
  "LWhis Dictation.app|LWhis Dictation|com.mikhail.lwhis.dictation|app_dictation.py|base"
)

if [[ ! -x "$PYTHON" ]]; then
  echo "Missing venv Python: $PYTHON" >&2
  exit 1
fi

PYTHON_INFO="$("$PYTHON" - <<'PY'
import sys
import sysconfig

print(sys.base_prefix)
print(sysconfig.get_config_var("VERSION") or f"{sys.version_info.major}.{sys.version_info.minor}")
print(sysconfig.get_config_var("INCLUDEPY") or "")
PY
)"

PYTHON_HOME="$(printf '%s\n' "$PYTHON_INFO" | sed -n '1p')"
PYTHON_VERSION="$(printf '%s\n' "$PYTHON_INFO" | sed -n '2p')"
INCLUDEPY="$(printf '%s\n' "$PYTHON_INFO" | sed -n '3p')"
PYTHON_LIB="$PYTHON_HOME/Python"

if [[ ! -r "$LAUNCHER" ]]; then
  echo "Missing launcher source: $LAUNCHER" >&2
  exit 1
fi
if [[ ! -r "$PLIST_TEMPLATE" ]]; then
  echo "Missing Info.plist template: $PLIST_TEMPLATE" >&2
  exit 1
fi
if [[ ! -r "$APP_ICON_SOURCE/AppIcon.icns" ]]; then
  echo "Missing app icon source: $APP_ICON_SOURCE/AppIcon.icns" >&2
  exit 1
fi
if [[ ! -d "$INCLUDEPY" ]]; then
  echo "Missing Python headers: $INCLUDEPY" >&2
  exit 1
fi
if [[ ! -x "$PYTHON_LIB" ]]; then
  echo "Missing Python framework binary: $PYTHON_LIB" >&2
  exit 1
fi

build_app() {
  local app_name="$1"
  local display_name="$2"
  local bundle_id="$3"
  local entrypoint="$4"
  local icon_flavor="$5"
  local smoke_mode="${6:-}"
  local app="$ROOT/$app_name"
  local out="$app/Contents/MacOS/LWhis"
  local plist="$app/Contents/Info.plist"

  rm -rf "$app"
  mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
  cp "$PLIST_TEMPLATE" "$plist"
  cp "$APP_ICON_SOURCE/AppIcon.icns" "$app/Contents/Resources/AppIcon.icns"
  if [[ -d "$APP_ICON_SOURCE/AppIcon.iconset" ]]; then
    /usr/bin/ditto "$APP_ICON_SOURCE/AppIcon.iconset" "$app/Contents/Resources/AppIcon.iconset"
  fi

  "$PLISTBUDDY" -c "Set :CFBundleName $display_name" "$plist"
  "$PLISTBUDDY" -c "Set :CFBundleDisplayName $display_name" "$plist"
  "$PLISTBUDDY" -c "Set :CFBundleIdentifier $bundle_id" "$plist"
  "$PLISTBUDDY" -c "Set :CFBundleExecutable LWhis" "$plist"
  "$PLISTBUDDY" -c "Set :CFBundleIconFile AppIcon" "$plist"

  "$PYTHON" "$ROOT/tools/app_icons.py" install --app "$app" --flavor "$icon_flavor"

  clang -Wall -Wextra -O2 \
    "-DLWHIS_PYTHON_HOME=\"$PYTHON_HOME\"" \
    "-DLWHIS_PYTHON_VERSION=\"$PYTHON_VERSION\"" \
    "-DLWHIS_ENTRYPOINT=\"$entrypoint\"" \
    -I"$INCLUDEPY" \
    "$LAUNCHER" \
    "$PYTHON_LIB" \
    -Wl,-rpath,"$PYTHON_HOME" \
    -o "$out"

  chmod 755 "$out"
  codesign --force --sign - "$app"

  echo "Built $out ($entrypoint)"

  if [[ "$smoke_mode" == "--smoke" ]]; then
    env PYTHONDONTWRITEBYTECODE=1 LWHIS_LAUNCHER_SMOKE=1 "$out"
  fi
}

for spec in "${APP_SPECS[@]}"; do
  IFS="|" read -r app_name display_name bundle_id entrypoint icon_flavor <<< "$spec"
  build_app "$app_name" "$display_name" "$bundle_id" "$entrypoint" "$icon_flavor" "${1:-}"
done
