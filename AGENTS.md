# Agent Instructions

## Product Boundary

This repository is the Dictation app plus the local ASR server.

Do not edit the sibling `../lwhis-live` repository unless the user explicitly asks for a cross-repo task.

## Primary Product Priority: Speed

The fastest possible path from speech to pasted text is the highest product
priority. No feature, diagnostic, UI state, persistence step, or refactor may
slow capture, ASR processing, or paste without explicitly surfacing the measured
or expected latency cost to the user and deciding that trade-off together.
Keep nonessential work off the critical path and test latency-sensitive changes.

Recognized text must be pasted as soon as it is accepted. HUD animation, progress
estimates, minimum visibility, queue-status checks, audio cues, and clipboard
restoration must never delay the paste. Hide or complete the HUD asynchronously
after posting the paste shortcut. Preserve this ordering in primary and retry
paths, and cover it with focused tests.

## Shared ASR Contract

These files are shared-contract files, not product-private files:

- `asr.py`
- `asr_client.py`
- `asr_models.py`
- `asr_server_process.py`
- `asr_transport.py`
- `live_decode.py`
- `live_models.py`
- `whisper_backend.py`

`asr_server.py` and `asr_scheduler.py` are owned by this repository.

If a task changes the ASR request/response shape, model catalog, decode behavior, backend capability metadata, server URL behavior, or fallback behavior, update both repositories in the same coordinated task and run both test suites.

## Cross-Product ASR Quality

Audio-quality, speech-activity, noise-gating, no-speech filtering,
hallucination-reduction, decode-option, and ASR-result filtering changes are
cross-product concerns.

When changing any of these behaviors in Live or Dictation:

- Inspect the sibling repository before implementation.
- Prefer shared utility modules with product-specific profiles over copied local logic.
- Update both repositories when the behavior is generally useful.
- If divergence is intentional, document why in the commit message and tests.
- Do not use text or phrase blacklists as the primary hallucination fix; first investigate acoustic gating, ASR metadata, capture behavior, and decode settings.
- Add focused tests in both products for shared behavior.
- Run both test suites and `tools/check_shared_drift.py` when shared utilities change.

## Shared Common Package

New cross-product functionality should live in this Dictation/ASR server repository's common package:

- `./lwhis_common`

Keep app-local files as thin compatibility shims when older import paths need
to keep working. Do not add new copied implementations to both product repos
when the behavior can be shared through `lwhis_common`.

## Vendored Shared Utilities

Some small utility files are copied into both repositories. If you change one of these files, run:

```bash
venv/bin/python tools/check_shared_drift.py
```

If the changed behavior should stay shared, sync the sibling copy in the same task. If the divergence is intentional, document it in the commit message.

## Public Snapshot Publishing

Keep the public repository `mchuguyev/lwhis-public` in mind when work reaches
a verified, useful state.

When local Dictation changes are committed, tested, public-audited, and likely
worth sharing, offer to publish a public-safe snapshot to `lwhis-public`.
Use a snapshot commit on top of the public repository history rather than
exposing private repository history. Do not push to the public repository
without explicit user confirmation.

After every successful local Dictation commit, run:

```bash
./scripts/post_commit_check.sh
```

Before the final response, include one explicit line:

- `Public snapshot: offered`
- `Public snapshot: not offered (<reason>)`
- `Public snapshot: blocked (<reason>)`

## Documentation Language

Keep repository documentation, setup instructions, comments, test fixtures, and user-facing strings in English. Do not add Cyrillic text to tracked files.

## Verification

For local Dictation changes, run focused tests in this repository.

For ASR contract or vendored shared utility changes, run:

```bash
./venv/bin/python -m unittest discover
../lwhis-live/venv/bin/python -m unittest discover
./venv/bin/python tools/check_shared_drift.py
```
