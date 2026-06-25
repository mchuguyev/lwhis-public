# Beam Search Experiment

These scripts are optional developer tools for comparing Greedy and Beam decode
modes on a local WAV file. They do not ship with audio samples and should not be
run on private recordings unless the output directory is also kept private.

## Current Backend

- Backend package: `mlx-whisper`
- Default model: `mlx-community/whisper-large-v3-mlx`
- Beam support is exposed through this repository's `whisper_backend.py` boundary.

## Quick Smoke

```bash
./venv/bin/python experiments/beam_search/smoke_beam_decode.py \
  --audio /path/to/local/audio.wav
```

## Longer Evaluation

Create a local windows JSON file outside the repository:

```json
[
  {
    "case_id": "sample-window",
    "session": "session-folder-name",
    "start_seconds": 60.0,
    "duration_seconds": 120.0,
    "expected_language": "eng",
    "note": "Local sample"
  }
]
```

Then run:

```bash
./venv/bin/python experiments/beam_search/long_window_eval.py \
  --sessions-dir /path/to/session/root \
  --windows-json /private/tmp/lwhis-beam-windows.json \
  --output-dir /private/tmp/lwhis-beam-long-eval
```

Do not commit generated JSON, Markdown summaries, raw transcript text, or audio
files from these experiments.
