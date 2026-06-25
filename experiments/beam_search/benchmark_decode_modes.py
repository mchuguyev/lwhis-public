"""Benchmark Greedy and Beam Search decode modes on local LWhis WAV snippets."""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import whisper_backend


DEFAULT_MODEL = "mlx-community/whisper-large-v3-mlx"


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    audio_path: Path
    start_seconds: float
    duration_seconds: float
    language: str | None = None


def default_cases(audio_path):
    return [
        BenchmarkCase("early_window", audio_path, 10.0, 10.3, None),
        BenchmarkCase("mid_window", audio_path, 58.0, 10.3, None),
        BenchmarkCase("longer_context_window", audio_path, 50.0, 15.0, None),
    ]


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


def _run_decode(chunk, *, model, language, beam_size):
    kwargs = {}
    if beam_size is not None:
        kwargs["beam_size"] = beam_size
    started = time.monotonic()
    result = whisper_backend.transcribe(
        chunk,
        path_or_hf_repo=model,
        language=language,
        initial_prompt=None,
        temperature=0.0,
        condition_on_previous_text=True,
        no_speech_threshold=0.65,
        hallucination_silence_threshold=1.0,
        verbose=None,
        **kwargs,
    )
    elapsed = time.monotonic() - started
    return {
        "beam_size": beam_size,
        "elapsed_seconds": round(elapsed, 3),
        "language": result.get("language"),
        "text": " ".join((result.get("text") or "").split()),
    }


def run_benchmark(*, model, audio_path, beam_sizes):
    info = whisper_backend.backend_info()
    results = []
    audio_cache = {}
    for case in default_cases(audio_path):
        if not case.audio_path.exists():
            results.append({
                "case": case.name,
                "skipped": f"missing audio: {case.audio_path}",
            })
            continue
        if case.audio_path not in audio_cache:
            audio_cache[case.audio_path] = _read_wav_mono(case.audio_path)
        audio, sample_rate = audio_cache[case.audio_path]
        chunk = _snippet(
            audio,
            sample_rate,
            start_seconds=case.start_seconds,
            duration_seconds=case.duration_seconds,
        )
        case_results = []
        for beam_size in beam_sizes:
            row = _run_decode(
                chunk,
                model=model,
                language=case.language,
                beam_size=beam_size,
            )
            row["load_ratio"] = round(row["elapsed_seconds"] / case.duration_seconds, 3)
            case_results.append(row)
        results.append({
            "case": case.name,
            "audio": str(case.audio_path),
            "start_seconds": case.start_seconds,
            "duration_seconds": case.duration_seconds,
            "language": case.language,
            "results": case_results,
        })
    return {
        "backend": info.__dict__,
        "model": model,
        "beam_sizes": beam_sizes,
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--beam-sizes",
        default="none,2,3,5",
        help="Comma-separated beam sizes. Use 'none' for Greedy.",
    )
    args = parser.parse_args()
    beam_sizes = [
        None if item.strip().lower() == "none" else int(item)
        for item in args.beam_sizes.split(",")
        if item.strip()
    ]
    print(json.dumps(
        run_benchmark(model=args.model, audio_path=args.audio, beam_sizes=beam_sizes),
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
