#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_TESTS=1
LAUNCH_APP=1
CHECK_ONLY=0

usage() {
  cat <<'TXT'
Usage: scripts/setup_local_app.sh [--check] [--skip-tests] [--no-launch]

Works from a Git checkout or an extracted source ZIP; no git init is needed.
--check validates local prerequisites without downloads, build, or launch.

Build a local source-first LWhis Dictation app:
  1. bootstrap Python environment;
  2. run tests unless --skip-tests is passed;
  3. build LWhis Dictation.app;
  4. run the public repository audit;
  5. launch the app unless --no-launch is passed.

macOS privacy permissions still require the human to click approval dialogs.
TXT
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)
      CHECK_ONLY=1
      ;;
    --skip-tests)
      RUN_TESTS=0
      ;;
    --no-launch)
      LAUNCH_APP=0
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  exec scripts/bootstrap_macos.sh --check
fi

step() {
  printf '\n==> %s\n' "$1"
}

step "Bootstrap local Python environment"
scripts/bootstrap_macos.sh

if [[ "$RUN_TESTS" -eq 1 ]]; then
  step "Run verification tests"
  scripts/run_tests.sh
else
  step "Skip verification tests"
fi

step "Build local app bundle"
scripts/build_app.sh

step "Run public repository audit"
scripts/audit_public_repo.sh

if [[ "$LAUNCH_APP" -eq 1 ]]; then
  step "Launch LWhis Dictation"
  /usr/bin/open -W -g -j "LWhis Dictation.app" &
else
  step "Skip app launch"
fi

cat <<'TXT'

Setup complete.

Human macOS steps:
1. Grant Microphone permission when macOS asks.
2. Grant Accessibility permission if paste does not work.
3. Restart LWhis Dictation after granting Accessibility.
4. Test in a text field: hold right Command, speak, release.

Generated output:
- LWhis Dictation.app

The app bundle is local build output and should not be committed.
TXT
