# Agent-Assisted Setup

This guide is for a coding agent helping a human set up LWhis Dictation on a new Mac.

## Rules

- Setup from a supplied source ZIP needs no GitHub or Hugging Face account, `HF_TOKEN`, or API key. The supported Turbo and Large V3 models are public downloads.
- Use the provided extracted source folder or clone. Do not clone a duplicate, require `.git`, or run `git init` on a current ZIP.
- Read [SETUP.md](SETUP.md) for prerequisites, source download access, and the older-ZIP workaround. If the snapshot repository is private, ask its owner to supply the source ZIP; do not require the recipient to create an account or change repository visibility.
- Do not automate macOS privacy approval. Pause and ask the human to grant permissions.
- Do not install Homebrew/system software or run privileged commands without the human's approval. Do not disable macOS security checks.
- Keep generated app bundles, logs, settings, WAV files, and debug captures out of git.
- If you touch shared ASR contract files, run `venv/bin/python tools/check_shared_drift.py`.

## Checklist

1. Put the source folder in a permanent location before building. Do not leave
it in a temporary extraction folder; the app depends on its source and `venv`.
From that folder, run the non-mutating prerequisite check:

```bash
./scripts/setup_local_app.sh --check
```

Expected: native Apple Silicon, framework Python 3.12 with headers, and Xcode
Command Line Tools. No downloads or build occur. For missing tools, ask the human
to complete `xcode-select --install`, install Homebrew from its official site if
needed, and run `brew install python@3.12`. Rerun the check afterward.
The scripts discover standard Python locations even with Finder's limited PATH.
For a custom location, pass `PYTHON_BIN=/absolute/path/to/python3.12`.

2. Prefer the one-command setup with tests enabled:

```bash
./scripts/setup_local_app.sh
```

Expected: bootstrap, tests, app build, source audit, and app launch all complete
without Git metadata. The human may alternatively double-click `Install.command`.
Before updating an existing installation, ask the human to quit Dictation and
Live and stop their ASR server. Do not kill active recordings to force an update.

Pause for macOS privacy permissions when required. Do not skip failed tests just
to finish installation. The companion Live checkout is optional; its absence
does not require downloading another repository.

If the one-command setup fails, use the individual steps below for diagnosis.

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

The distribution is source-first: build locally from the ZIP or cloned source.
`Install.command` only launches the setup script. Do not create a DMG or portable
app bundle unless a separate task explicitly asks for it. Do not remove or move
the source folder or `venv` after setup.

Use `scripts/setup_local_app.sh --no-launch` when you need to verify setup in an
automation context without opening the app.

If dictation records but does not paste, open System Settings and grant Accessibility to LWhis Dictation, then restart the app.

The first use downloads the selected model; it is not bundled in the ZIP. Allow
internet access and wait for this download or cache warmup before testing. Later
recognition runs locally, and another uncached model requires another download.

If another app already owns the ASR server port, check whether it is a compatible
shared server in use by Live. Do not stop a busy server. Ask the human before
restarting an incompatible or stale server.
