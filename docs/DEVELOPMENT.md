# Development

## Primary Priority: Speech-to-Paste Latency

Optimize for the earliest possible paste. Keep HUD updates, diagnostics, and
settings writes off the capture, recognition, and paste critical path. If a
change might increase latency, quantify or estimate the cost and raise the
trade-off explicitly before accepting it. The HUD must never hold the paste.
Set `DICTATION_SHORT_TRANSCRIBING_UNTIL_PASTE` in `dictation_app.py` to `False`
to restore the former 0.5-second short `Transcribing` auto-hide behavior.

The user-approved Dictation punctuation trial uses `DICTATION_MIXED_PROMPT_STYLE`
in `dictation_app.py`: `sentence_terms` formats the mixed-language glossary as
`AWS. GCP.`; `terms` restores `AWS, GCP`. English-only and Live prompts intentionally
remain unchanged pending validation. This changes the first-pass prompt, not the
number of ASR attempts. On one 98.7-second recording, the trial averaged 2.5 seconds
slower than the comma-list prompt across two runs; this is not a general benchmark.

## Repository Boundary

This repository owns:

- Dictation app shell and menu;
- right-Command recording flow;
- pasteboard and Accessibility flow;
- audio ducking;
- local ASR server;
- shared ASR contract source of truth for the companion Live repository.

The sibling `../lwhis-live` repository owns Live Transcriber.

## Common Commands

```bash
scripts/run_tests.sh
bash scripts/test_native_ui.sh
scripts/build_app.sh
scripts/audit_public_repo.sh
```

## Shared ASR Contract

These files are shared with `../lwhis-live`:

- `asr.py`
- `asr_client.py`
- `asr_models.py`
- `asr_server_process.py`
- `asr_transport.py`
- `live_decode.py`
- `live_models.py`
- `whisper_backend.py`

After changing any of them, sync the sibling copy and run:

```bash
venv/bin/python tools/check_shared_drift.py
```

Also run both repositories' unit tests.

## Runtime State

Do not write settings, logs, locks, or debug captures into the source tree. Use `app_paths.py` for app-owned storage paths.

## Vendored Backend

`vendor/mlx_whisper_beam` is intentionally tracked because `whisper_backend.py` uses it for Beam decode support. Treat maintenance comments inside vendored code as upstream notes, not product backlog. Change vendored code only when updating or replacing the backend deliberately.

## Packaging

`tools/build_macos_app.sh` builds `LWhis Dictation.app` from:

- `packaging/macos/Info.plist`
- `assets/appicon/`
- native `Contents/MacOS/LWhis Dictation` launcher
- copied `Contents/Helpers/LWhis Dictation` Python helper plus `pyvenv.cfg` and `lib`
- nested native helper apps for `LWhis ASR Server`, `LWhis ASR Tracker`, and `LWhis Dictation Restart`
- `tools/lwhis_launcher.c`
- the local `venv`

Generated `.app` bundles are ignored by git.

Bootstrap and bundle replacement refuse to proceed while Dictation, Live, or ASR
is running. A build is signed and smoke-tested in a separate sibling bundle before
activation; a failed build keeps the existing app. These source-first bundles still
load the repository and shared venv, so source/dependency updates also require an
idle maintenance window. The guard is not an OS-wide lock: do not launch either app
while an update is in progress.

Native AppKit layout tests are opt-in. Run `bash scripts/test_native_ui.sh` in a
macOS desktop session with a built bundle. The native accessory launcher avoids
the generic Python Dock icon; panels stay offscreen and activation is prohibited.
Ordinary unit-test discovery never initializes a GUI application for these tests.
