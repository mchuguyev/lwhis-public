# Setup

## Prerequisites

- macOS on Apple Silicon
- Python 3.12 available as `python3.12`
- Xcode Command Line Tools

Install Xcode Command Line Tools if needed:

```bash
xcode-select --install
```

## Bootstrap

For the normal source-first setup, run the one-command wrapper:

```bash
cd lwhis
scripts/setup_local_app.sh
```

It bootstraps dependencies, runs tests, builds the app, runs the public audit,
and launches the generated app bundle.
The companion Live checkout is optional. Verification skips the shared-file
comparison only when the default sibling is absent; an existing incomplete or
diverged checkout still fails verification.

If you need the individual steps, run them as described below.

```bash
cd lwhis
scripts/bootstrap_macos.sh
```

The script checks Apple Silicon, Python 3.12, and Xcode Command Line Tools. It
then creates `venv`, installs runtime dependencies, and runs a Python import
smoke test.

If Python 3.12 is installed in a non-standard location, pass it explicitly:

```bash
PYTHON_BIN=/path/to/python3.12 scripts/bootstrap_macos.sh
```

## Build The App

```bash
scripts/build_app.sh
```

Expected result:

```text
Built .../LWhis Dictation.app/Contents/MacOS/LWhis Dictation (app_dictation.py)
```

## Launch

```bash
/usr/bin/open -W -g -j "LWhis Dictation.app"
```

To launch Dictation automatically at macOS login after building the app, run:

```bash
./venv/bin/python scripts/install_login_agents.py
```

This installs the Dictation login agent only. It does not configure other apps.

## Distribution Model

Use the source-first flow for now:

1. Clone the repository.
2. Run `scripts/bootstrap_macos.sh`.
3. Run `scripts/build_app.sh`.
4. Launch the locally generated `LWhis Dictation.app`.

The `.app` bundle is machine-local build output and stays ignored by git. A DMG
or installer is deferred unless this flow turns out to be too manual for friends.

## Permissions

macOS may ask for:

- Microphone: required to record dictation audio.
- Accessibility: required to paste text into the active app.
- Apple Events for Music: optional; only needed when audio ducking uses Apple Music volume fallback.

If Accessibility is granted while the app is already running, restart the app.

## Verify

```bash
scripts/run_tests.sh
scripts/audit_public_repo.sh
```

## Wrapper Options

Skip tests:

```bash
scripts/setup_local_app.sh --skip-tests
```

Build and verify without launching the app:

```bash
scripts/setup_local_app.sh --no-launch
```
