"""Smoke-test Greedy and Beam Search decode modes on a local LWhis WAV.

This script intentionally does not commit or create audio. Pass an explicit
local WAV path when running it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import whisper_backend


DEFAULT_MODEL = "mlx-community/whisper-large-v3-mlx"


def _read_wav_mono(path):
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, sample_rate


def _snippet(audio, sample_rate, *, start_seconds, duration_seconds):
    start = int(start_seconds * sample_rate)
    end = int((start_seconds + duration_seconds) * sample_rate)
    return audio[start:end]


def _run_decode(audio, *, model, beam_size):
    kwargs = {}
    if beam_size is not None:
        kwargs["beam_size"] = beam_size
    started = time.monotonic()
    result = whisper_backend.transcribe(
        audio,
        path_or_hf_repo=model,
        language=None,
        temperature=0.0,
        condition_on_previous_text=True,
        no_speech_threshold=0.65,
        hallucination_silence_threshold=1.0,
        verbose=None,
        **kwargs,
    )
    elapsed = time.monotonic() - started
    text = " ".join((result.get("text") or "").split())
    return {
        "beam_size": beam_size,
        "elapsed_seconds": round(elapsed, 3),
        "load_ratio": None,
        "language": result.get("language"),
        "text": text,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--start", type=float, default=58.0)
    parser.add_argument("--duration", type=float, default=5.0)
    args = parser.parse_args()

    audio_path = args.audio
    if not audio_path.exists():
        raise SystemExit("Audio file not found. Pass --audio /path/to/audio.wav.")

    audio, sample_rate = _read_wav_mono(audio_path)
    chunk = _snippet(
        audio,
        sample_rate,
        start_seconds=args.start,
        duration_seconds=args.duration,
    )
    if chunk.size == 0:
        raise SystemExit("Selected audio snippet is empty.")

    info = whisper_backend.backend_info()
    rows = []
    for beam_size in (None, 2, 3):
        row = _run_decode(chunk, model=args.model, beam_size=beam_size)
        row["load_ratio"] = round(row["elapsed_seconds"] / args.duration, 3)
        rows.append(row)

    print(json.dumps(
        {
            "backend": info.__dict__,
            "audio": str(audio_path),
            "start_seconds": args.start,
            "duration_seconds": args.duration,
            "model": args.model,
            "results": rows,
        },
        indent=2,
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()
