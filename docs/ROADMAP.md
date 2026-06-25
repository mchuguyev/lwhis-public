# Roadmap

## Near Term

- Investigate rare dictation punctuation regressions with saved debug dictation bundles.
- Keep Dictation and Live repository boundaries clear.

## Later

- Better model cache management.
- Cleaner ASR server lifecycle controls.
- More structured debug bundle export for bug reports.
- Optional packaged installer or DMG if the source-first flow is still too manual.

## Notes

- `vendor/mlx_whisper_beam` is an active backend dependency for Beam decode support. Maintenance comments inside that vendored code are upstream implementation notes, not this product roadmap.
- Distribution decision: use source-first local builds for friends now. DMG or installer work is deferred until this flow proves too manual.

## Not Planned In This Pass

- Cloud ASR.
- Hosted services.
- Notarized distribution.
- Non-macOS support.
