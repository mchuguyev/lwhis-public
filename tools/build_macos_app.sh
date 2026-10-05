#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAUNCHER="$ROOT/tools/lwhis_launcher.c"
PYTHON="$ROOT/venv/bin/python"
PLISTBUDDY="/usr/libexec/PlistBuddy"
LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
PLIST_TEMPLATE="$ROOT/packaging/macos/Info.plist"
APP_ICON_SOURCE="$ROOT/assets/appicon"

APP_SPECS=(
  "LWhis Dictation.app|LWhis Dictation|com.mikhail.lwhis.dictation|app_dictation.py|base"
)

if [[ ! -x "$PYTHON" ]]; then
  echo "Missing venv Python: $PYTHON" >&2
  exit 1
fi

"$PYTHON" "$ROOT/tools/check_update_idle.py"
STAGING_APP=""
trap 'if [[ -n "$STAGING_APP" ]]; then rm -rf "$STAGING_APP"; fi' EXIT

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
if [[ ! -r "$ROOT/venv/pyvenv.cfg" ]]; then
  echo "Missing venv pyvenv.cfg: $ROOT/venv/pyvenv.cfg" >&2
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

compile_launcher() {
  local out="$1"
  local entrypoint="$2"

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
}

register_bundle() {
  local bundle="$1"
  if [[ -x "$LSREGISTER" ]]; then
    "$LSREGISTER" -f "$bundle" || echo "Warning: Launch Services registration failed for $bundle" >&2
  fi
}

install_native_helper_app() {
  local app="$1"
  local source_plist="$2"
  local helper_name="$3"
  local helper_bundle_id="$4"
  local entrypoint="$5"
  local helper_app="$app/Contents/Helpers/$helper_name.app"
  local helper_plist="$helper_app/Contents/Info.plist"
  local helper_out="$helper_app/Contents/MacOS/$helper_name"
  local python_helper="$helper_app/Contents/Helpers/$helper_name"

  rm -rf "$helper_app"
  mkdir -p "$helper_app/Contents/MacOS" "$helper_app/Contents/Helpers" "$helper_app/Contents/Resources"
  cp "$source_plist" "$helper_plist"
  cp "$app/Contents/Resources/AppIcon.icns" "$helper_app/Contents/Resources/AppIcon.icns"
  cp "$PYTHON" "$python_helper"
  cp "$ROOT/venv/pyvenv.cfg" "$helper_app/Contents/pyvenv.cfg"
  ln -sfn "$ROOT/venv/lib" "$helper_app/Contents/lib"

  "$PLISTBUDDY" -c "Set :CFBundleName $helper_name" "$helper_plist"
  "$PLISTBUDDY" -c "Set :CFBundleDisplayName $helper_name" "$helper_plist"
  "$PLISTBUDDY" -c "Set :CFBundleIdentifier $helper_bundle_id" "$helper_plist"
  "$PLISTBUDDY" -c "Set :CFBundleExecutable $helper_name" "$helper_plist"
  "$PLISTBUDDY" -c "Set :CFBundleIconFile AppIcon" "$helper_plist"

  compile_launcher "$helper_out" "$entrypoint"
  chmod 755 "$python_helper"
  codesign --force --sign - "$python_helper"
  codesign --force --deep --sign - "$helper_app"
}

build_app() {
  local app_name="$1"
  local display_name="$2"
  local bundle_id="$3"
  local entrypoint="$4"
  local icon_flavor="$5"
  local smoke_mode="${6:-}"
  local destination="$ROOT/$app_name"
  local app="$ROOT/.${display_name}.build.$$.app"
  local backup="$ROOT/.${display_name}.previous.$$.app"
  local out="$app/Contents/MacOS/$display_name"
  local helper="$app/Contents/Helpers/$display_name"
  local plist="$app/Contents/Info.plist"

  if [[ -e "$app" || -e "$backup" ]]; then
    echo "Build staging path already exists; refusing to overwrite it." >&2
    return 1
  fi
  STAGING_APP="$app"
  mkdir -p "$app/Contents/MacOS" "$app/Contents/Helpers" "$app/Contents/Resources"
  cp "$PLIST_TEMPLATE" "$plist"
  cp "$APP_ICON_SOURCE/AppIcon.icns" "$app/Contents/Resources/AppIcon.icns"
  if [[ -d "$APP_ICON_SOURCE/AppIcon.iconset" ]]; then
    /usr/bin/ditto "$APP_ICON_SOURCE/AppIcon.iconset" "$app/Contents/Resources/AppIcon.iconset"
  fi

  "$PLISTBUDDY" -c "Set :CFBundleName $display_name" "$plist"
  "$PLISTBUDDY" -c "Set :CFBundleDisplayName $display_name" "$plist"
  "$PLISTBUDDY" -c "Set :CFBundleIdentifier $bundle_id" "$plist"
  "$PLISTBUDDY" -c "Set :CFBundleExecutable $display_name" "$plist"
  "$PLISTBUDDY" -c "Set :CFBundleIconFile AppIcon" "$plist"

  "$PYTHON" "$ROOT/tools/app_icons.py" install --app "$app" --flavor "$icon_flavor"

  cp "$PYTHON" "$helper"
  cp "$ROOT/venv/pyvenv.cfg" "$app/Contents/pyvenv.cfg"
  ln -sfn "$ROOT/venv/lib" "$app/Contents/lib"
  chmod 755 "$helper"

  compile_launcher "$out" "$entrypoint"
  install_native_helper_app "$app" "$plist" "LWhis ASR Server" "$bundle_id.asr-server" "asr_server.py"
  install_native_helper_app "$app" "$plist" "LWhis ASR Tracker" "$bundle_id.asr-tracker" "asr_server.py"
  install_native_helper_app "$app" "$plist" "LWhis Dictation Restart" "$bundle_id.restart" "dictation_restart.py"
  codesign --force --sign - "$helper"
  codesign --force --deep --sign - "$app"
  touch "$app"

  if [[ "$smoke_mode" == "--smoke" ]]; then
    env PYTHONDONTWRITEBYTECODE=1 LWHIS_LAUNCHER_SMOKE=1 "$out"
  fi
  "$PYTHON" "$ROOT/tools/check_update_idle.py"
  if [[ -e "$destination" ]]; then
    mv "$destination" "$backup"
  fi
  if ! mv "$app" "$destination"; then
    if [[ -e "$backup" ]]; then mv "$backup" "$destination"; fi
    return 1
  fi
  STAGING_APP=""
  if [[ -e "$backup" ]]; then rm -rf "$backup"; fi
  register_bundle "$destination"
  for helper_app in "$destination/Contents/Helpers/"*.app; do
    register_bundle "$helper_app"
  done
  echo "Built $destination/Contents/MacOS/$display_name ($entrypoint)"
}

for spec in "${APP_SPECS[@]}"; do
  IFS="|" read -r app_name display_name bundle_id entrypoint icon_flavor <<< "$spec"
  build_app "$app_name" "$display_name" "$bundle_id" "$entrypoint" "$icon_flavor" "${1:-}"
done
