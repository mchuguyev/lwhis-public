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

## Last Dictation Paste Shortcut

`dictation_paste_hotkey.py` consumes Left Command+Shift+V with an active macOS
event tap, before the foreground app handles the chord. Either Shift key works.
Command+V, Right Command+Shift+V, and combinations with Option or Control pass
through. The paste chord does not use the Right Command recording trigger.
Accessibility permission is required. Help lists the shortcut; a failed tap
appears in Last Issue.

The chord cancels the pending recording hold or active dictation, then dispatches
clipboard work to a worker. It never waits for capture cleanup, audio, or HUD
animation. The normal recording threshold and paste timing remain unchanged.
Synthetic paste events are tagged to prevent recursion while V remains held.
This explicit copy-and-paste keeps Last Dictation on the clipboard and invalidates
any pending clipboard restoration. Ordinary dictation still restores the prior
clipboard. Reusing Last Dictation does not increment the processed-request counter.

The Shortcuts window is a lazily created, reusable native panel with action names,
secondary hints, and separate keycaps. It is nonmodal and adds no work to capture,
recognition, or paste. System fonts and semantic AppKit colors follow macOS appearance.

## Last Dictations Text History

`dictation_history.py` keeps ten accepted texts in insertion order and exposes an
immutable newest-first snapshot for the Last Dictations menu. Each asynchronous
write contains the entire bounded queue, so coalescing writes cannot drop entries
added during an earlier save. Publication uses an atomic replacement with private
file permissions. Capture, ASR, and paste never wait for history I/O; enqueue only
after posting the paste and requesting HUD dismissal. Accepted text is retained
even when paste fails. Silence, rejection, cancellation before insertion, and
copying an existing item do not add history entries. Graceful shutdown flushes
pending history outside the dictation path. Legacy import runs once at startup.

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

## Segment Density Guard

The common ASR filter applies the existing six-words-per-second heuristic to
individual segments, without a tail-duration or decode-window cutoff. Removal
requires at least two words, excessive density, and weak or absent acoustic
support. Dense speech with sufficient acoustic support is kept. This is a
conservative heuristic, not a physical speech-rate limit.

Density-based removal is disabled for missing, non-finite, zero-duration,
overlapping, out-of-audio, or contradictory segment/word timestamps. The existing
silence guard still checks the neighborhood of a collapsed timestamp. Ambiguous
mapping between aggregate text and segment text preserves the original result.

Dictation keeps its existing silence-tail policy, then uses density-only cleanup
for all remaining segments. Ordinary segments do not trigger another audio scan.
Live reuses its existing per-segment acoustic pass for both checks. Cleanup keeps
text and retained metadata aligned without mutating the raw ASR result; Dictation
debug bundles store both cleanup steps. No extra inference or HUD wait is added.
Run both product suites and benchmark cleanup latency before changing this rule.

## Compression Scores and Recovery

Whisper's `compression_ratio` describes a whole decoder window, before alignment
can remove text, and is copied onto its segments. A high score is rechecked using
the retained text of consecutive segments with the same finite, nonnegative
`seek`. Checking a whole window still catches loops split across segments. Raw
metadata stays unchanged for diagnostics. Missing window identity keeps the
conservative metadata gate; language, acoustic, density, and timing checks remain.

Confirmed compression suspects also qualify for local acoustic inspection in
Dictation's otherwise density-only cleanup. Removal requires silence, reliable
timestamps, and exact segment-to-transcript mapping. Uncertain words are kept for
the result gate rather than silently deleted. Live uses the same common filter.

Only Dictation adds one recovery pass for a rejected, nonempty quality result
with unresolved compression/repetition, at least five seconds of audio, and one
second of acoustic activity. It removes the prompt and previous-text conditioning,
retaining Beam 3, word timestamps, and the normal no-speech threshold. Accepted
text never triggers a retry. Recovery uses the existing queue/Second Attempt HUD
and pastes before hiding it. Live retains its existing refinement/recovery policy.

Ordinary results add no ASR pass or acoustic scan. High-score results need a small
text-compression check; unresolved failures can cost one full additional decode.
Both product suites cover the common rule; Dictation tests cover the retry bound,
decode options, and paste-before-HUD ordering. Never add production recordings or
their transcripts to fixtures or public snapshots.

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
