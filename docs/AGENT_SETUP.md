# Agent-Assisted Setup

This guide is for a coding agent helping a human set up LWhis Dictation on a new Mac.

## Rules

- Do not ask for secrets unless a command clearly needs them.
- Do not automate macOS privacy approval. Pause and ask the human to grant permissions.
- Keep generated app bundles, logs, settings, WAV files, and debug captures out of git.
- If you touch shared ASR contract files, run `venv/bin/python tools/check_shared_drift.py`.

## Checklist

1. Prefer the one-command setup:

```bash
scripts/setup_local_app.sh
```

Expected: bootstrap, tests, app build, public audit, and app launch all complete.
Pause for the human only when macOS asks for privacy permissions.

If the one-command setup fails, continue with the individual checks below.

2. Check platform:

```bash
uname -m
python3.12 --version
xcode-select -p
```

Expected: Apple Silicon architecture, Python 3.12, and installed Xcode Command
Line Tools. If `xcode-select -p` fails, ask the human to run
`xcode-select --install`.

3. Bootstrap:

```bash
scripts/bootstrap_macos.sh
```

Expected: the script creates `venv`, installs requirements, and prints
`Python dependency smoke: OK`.

4. Run tests:

```bash
scripts/run_tests.sh
```

5. Build app:

```bash
scripts/build_app.sh
```

Expected: the script prints a built `LWhis Dictation.app/Contents/MacOS/LWhis Dictation`
path. The app bundle is generated output and should not be committed.

6. Optional: create a Desktop shortcut when the human asks for one:

```bash
scripts/create_desktop_shortcut.sh
```

This creates a symlink from `~/Desktop/LWhis Dictation.app` to the built local
app bundle. Use this script instead of copying the bundle to Desktop or writing
one-off Finder/AppleScript snippets. It is safe to rerun when the existing
shortcut already points to the same bundle, and it refuses to replace unrelated
files.

7. Ask the human to launch:

```bash
/usr/bin/open -W -g -j "LWhis Dictation.app"
```

8. Ask the human to grant Microphone and Accessibility permissions if macOS prompts.

9. Ask the human to test:

- click into a text field;
- hold right `Command`;
- speak one sentence;
- release the key;
- confirm text is pasted.

## Handoff Notes

The current distribution decision is source-first: build the app locally from
tracked source assets. Do not create a DMG or installer unless a separate task
explicitly asks for it.

Use `scripts/setup_local_app.sh --no-launch` when you need to verify setup in an
automation context without opening the app.

If dictation records but does not paste, open System Settings and grant Accessibility to LWhis Dictation, then restart the app.

If the model takes a long time on first use, wait for model download or cache warmup.

If another app already owns the ASR server port, stop the stale `asr_server` process and retry.
