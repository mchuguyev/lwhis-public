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

When adding shared behavior:

1. Put the implementation in `lwhis_common` inside the Dictation/ASR server repo.
2. Keep Live- or Dictation-specific thresholds/settings as named profiles or
   product wrappers.
3. Add focused product tests only for product integration behavior.
4. Run both app test suites and `tools/check_shared_drift.py`.
