# Shared Code

LWhis Live and LWhis Dictation share cross-product Python functionality through
the Dictation/ASR server repository:

```text
Live repo view:      ../lwhis/lwhis_common
Dictation repo view: ./lwhis_common
```

Use this package for behavior that must stay identical across the apps, such as
ASR contracts, speech/audio-quality filtering, hallucination safeguards, decode
helpers, and other cross-product utilities.

The Dictation repo owns this package because it also owns the local ASR server.
Do not create a separate Git remote/project for shared ASR code unless that
project ownership decision changes.

Product repositories may keep small compatibility shims for existing import
paths. For example, `asr_audio_filter.py` remains in each app repo so old imports
continue to work, but the implementation lives in `lwhis_common.asr_audio_filter`.

## Loading And Installation

The common package is installable from this repository. Both bootstrap scripts
install it in editable mode after installing the pinned application dependencies.
For a custom checkout location, set `LWHIS_COMMON_ROOT` to the Dictation repository
before running bootstrap. The package can also be installed directly:

```bash
venv/bin/python -m pip install --no-deps --no-build-isolation -e /path/to/dictation
```

The compatibility shim uses the canonical `lwhis_common.asr_audio_filter` module,
so direct and legacy imports share the same functions and data classes. A
Dictation checkout finds its own package by contents, not folder name. Live
retains the sibling-source fallback and can use an installed package without a
sibling checkout. An explicit invalid common root fails clearly.

The utility wheel contains only `lwhis_common`, not the ASR server or either app.
For a server in a custom source location, set `LWHIS_ASR_SERVER_ROOT`, or set
`LWHIS_COMMON_ROOT` to the source repository containing `asr_server.py`.

## Dependency Baseline

Core requirements are pinned to the verified macOS arm64 / Python 3.12 runtime.
`requirements-constraints.txt` also pins its transitive dependency closure and is
kept identical in both products by the drift checker. Optional diarization and
calendar integrations are outside the core lock. The unused Python Quartz
framework dependency is omitted; native Quartz calls use the existing system
framework path.

Update pins as a coordinated, tested dependency change. Bootstrap must not be
used to upgrade an environment during an active recording or ASR request.

## Shared Changes
When adding shared behavior:

1. Put the implementation in `lwhis_common` inside the Dictation/ASR server repo.
2. Keep Live- or Dictation-specific thresholds/settings as named profiles or
   product wrappers.
3. Add focused product tests only for product integration behavior.
4. Run both app test suites and `tools/check_shared_drift.py`.

Dictation removes unsupported trailing segments while preserving interior text:
its whole-recording decode already handles interior pauses. Live applies the
same acoustic evidence to individual segments throughout its continuous stream
and offline regions. Both paths preserve weak audio, missing audio evidence,
and aggregate text that cannot be aligned with the returned segments.

## Whisper Word Alignment

Both vendored MLX backends pass the current `DecodingResult.audio_features` to
`lwhis_common.whisper_alignment` through their timing module. Alignment runs the
same decoder and timestamp calculations without encoding the same window again.
Features are passed explicitly, never cached across windows, retries, or models.
Calls without features retain the original mel-based forward pass.

This benefits Dictation requests with word timestamps and Live final/repair
requests using MLX. Short Dictation and normal streaming Live requests without
word timestamps are unchanged, as is the separate whisper.cpp backend. Decode
settings, no-speech filtering, probabilities, and timestamp rules are unchanged.

`common_package.py` provides the existing source/installed-package loading rules
to both audio filtering and alignment. The drift checker covers the loader and
the vendored transcription/timing hooks as well as common-package presence.
