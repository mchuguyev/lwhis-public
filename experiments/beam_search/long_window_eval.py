"""Evaluate Greedy vs Beam on longer local LWhis windows.

Raw transcripts are written only to the selected output directory. The markdown
summary intentionally contains metrics and flags, not private transcript text.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import whisper_backend


DEFAULT_MODEL = "mlx-community/whisper-large-v3-mlx"
DEFAULT_OUTPUT_DIR = Path("/private/tmp/lwhis-beam-long-eval")
DEFAULT_BEAM_SIZES = (None, 2)
DEFAULT_CHUNK_SECONDS = 15.0
DEFAULT_OVERLAP_SECONDS = 4.0


@dataclass(frozen=True)
class EvalWindow:
    case_id: str
    session: str
    start_seconds: float
    duration_seconds: float
    expected_language: str
    note: str


def decode_label(beam_size):
    return "Greedy" if beam_size is None else f"Beam {beam_size}"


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
    start = max(0, int(start_seconds * sample_rate))
    end = min(len(audio), int((start_seconds + duration_seconds) * sample_rate))
    return audio[start:end]


def chunk_spans(duration_seconds, *, chunk_seconds, overlap_seconds):
    if duration_seconds <= 0:
        return []
    step = max(0.1, chunk_seconds - overlap_seconds)
    spans = []
    start = 0.0
    while start < duration_seconds:
        end = min(duration_seconds, start + chunk_seconds)
        spans.append((round(start, 3), round(end, 3)))
        if end >= duration_seconds:
            break
        start += step
    return spans


def audio_rms(audio):
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio))))


def _words(text):
    return re.findall(r"[\w']+", (text or "").lower(), flags=re.UNICODE)


def language_script_stats(text):
    latin = len(re.findall(r"[A-Za-z]", text or ""))
    cyrillic = len(re.findall(r"[\u0410-\u044f\u0401\u0451]", text or ""))
    total = latin + cyrillic
    latin_ratio = latin / total if total else 0.0
    cyrillic_ratio = cyrillic / total if total else 0.0
    if total == 0:
        dominant = "empty"
    elif latin_ratio >= 0.75:
        dominant = "latin"
    elif cyrillic_ratio >= 0.75:
        dominant = "cyrillic"
    else:
        dominant = "mixed"
    return {
        "latin_letters": latin,
        "cyrillic_letters": cyrillic,
        "latin_ratio": round(latin_ratio, 3),
        "cyrillic_ratio": round(cyrillic_ratio, 3),
        "dominant_script": dominant,
    }


def _repetition_score(words):
    if len(words) < 3:
        return 0.0
    adjacent_repeats = sum(1 for left, right in zip(words, words[1:]) if left == right)
    top_count = max(words.count(word) for word in set(words))
    return max(adjacent_repeats / max(1, len(words) - 1), top_count / len(words))


def flag_text_quality(text, *, expected_language, rms):
    words = _words(text)
    stats = language_script_stats(text)
    flags = []

    if not words:
        flags.append("empty")
    if _repetition_score(words) >= 0.28:
        flags.append("repetition")
    if rms < 0.003 and len(words) >= 8:
        flags.append("low-rms-text")

    if expected_language == "rus" and stats["latin_ratio"] >= 0.25:
        flags.append("language-drift")
    elif expected_language == "eng" and stats["cyrillic_ratio"] >= 0.10:
        flags.append("language-drift")
    elif expected_language == "mix" and stats["dominant_script"] not in ("mixed", "latin", "cyrillic"):
        flags.append("language-drift")

    return flags or ["ok"]


def _run_decode(chunk, *, model, expected_language, beam_size):
    kwargs = {}
    if beam_size is not None:
        kwargs["beam_size"] = beam_size
    started = time.monotonic()
    result = whisper_backend.transcribe(
        chunk,
        path_or_hf_repo=model,
        language=None,
        initial_prompt=None,
        temperature=0.0,
        condition_on_previous_text=True,
        no_speech_threshold=0.65,
        hallucination_silence_threshold=1.0,
        verbose=None,
        **kwargs,
    )
    elapsed = time.monotonic() - started
    text = " ".join((result.get("text") or "").split())
    rms = audio_rms(chunk)
    script_stats = language_script_stats(text)
    return {
        "decode": decode_label(beam_size),
        "beam_size": beam_size,
        "elapsed_seconds": round(elapsed, 3),
        "detected_language": result.get("language"),
        "word_count": len(_words(text)),
        "char_count": len(text),
        "rms": round(rms, 5),
        "script": script_stats,
        "flags": flag_text_quality(text, expected_language=expected_language, rms=rms),
        "text": text,
    }


def _run_decode_live_like(window_audio, sample_rate, *, model, expected_language, beam_size, chunk_seconds, overlap_seconds):
    texts = []
    detected_languages = []
    elapsed_total = 0.0
    spans = chunk_spans(
        len(window_audio) / sample_rate if sample_rate else 0.0,
        chunk_seconds=chunk_seconds,
        overlap_seconds=overlap_seconds,
    )
    for start, end in spans:
        chunk = _snippet(
            window_audio,
            sample_rate,
            start_seconds=start,
            duration_seconds=end - start,
        )
        row = _run_decode(
            chunk,
            model=model,
            expected_language=expected_language,
            beam_size=beam_size,
        )
        if row["text"]:
            texts.append(row["text"])
        if row.get("detected_language"):
            detected_languages.append(row["detected_language"])
        elapsed_total += row["elapsed_seconds"]

    text = " ".join(texts)
    rms = audio_rms(window_audio)
    script_stats = language_script_stats(text)
    detected_language = detected_languages[0] if detected_languages else None
    return {
        "decode": decode_label(beam_size),
        "beam_size": beam_size,
        "elapsed_seconds": round(elapsed_total, 3),
        "detected_language": detected_language,
        "detected_languages": detected_languages,
        "word_count": len(_words(text)),
        "char_count": len(text),
        "rms": round(rms, 5),
        "script": script_stats,
        "flags": flag_text_quality(text, expected_language=expected_language, rms=rms),
        "text": text,
        "chunk_count": len(spans),
    }


def _load_windows(path):
    payload = json.loads(path.read_text())
    return tuple(EvalWindow(**item) for item in payload)


def _write_checkpoint(output_dir, payload):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "long_window_eval.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2)
    )
    windows = [EvalWindow(**item) for item in payload["windows"]]
    (output_dir / "long_window_eval_summary.md").write_text(
        markdown_summary(windows, payload["results"])
    )


def evaluate_windows(
    *,
    windows,
    sessions_dir,
    model,
    beam_sizes,
    chunk_seconds=DEFAULT_CHUNK_SECONDS,
    overlap_seconds=DEFAULT_OVERLAP_SECONDS,
    output_dir=None,
):
    backend = whisper_backend.backend_info()
    audio_cache = {}
    payload = {
        "backend": backend.__dict__,
        "model": model,
        "sessions_dir": str(sessions_dir),
        "beam_sizes": list(beam_sizes),
        "chunk_seconds": chunk_seconds,
        "overlap_seconds": overlap_seconds,
        "windows": [asdict(window) for window in windows],
        "results": [],
    }
    for window in windows:
        audio_path = sessions_dir / window.session / "audio.wav"
        if not audio_path.exists():
            payload["results"].append({
                **asdict(window),
                "decode": "--",
                "skipped": f"missing audio: {audio_path}",
            })
            if output_dir:
                _write_checkpoint(output_dir, payload)
            continue
        if audio_path not in audio_cache:
            audio_cache[audio_path] = _read_wav_mono(audio_path)
        audio, sample_rate = audio_cache[audio_path]
        window_audio = _snippet(
            audio,
            sample_rate,
            start_seconds=window.start_seconds,
            duration_seconds=window.duration_seconds,
        )
        actual_duration = len(window_audio) / sample_rate if sample_rate else 0.0
        for beam_size in beam_sizes:
            row = _run_decode_live_like(
                window_audio,
                sample_rate,
                model=model,
                expected_language=window.expected_language,
                beam_size=beam_size,
                chunk_seconds=chunk_seconds,
                overlap_seconds=overlap_seconds,
            )
            row.update(asdict(window))
            row["actual_duration_seconds"] = round(actual_duration, 3)
            row["load_ratio"] = (
                round(row["elapsed_seconds"] / actual_duration, 3)
                if actual_duration > 0
                else math.inf
            )
            payload["results"].append(row)
            print(
                f"{window.case_id} {row['decode']}: "
                f"load={row['load_ratio']:.3f}x words={row['word_count']} flags={','.join(row['flags'])}",
                flush=True,
            )
            if output_dir:
                _write_checkpoint(output_dir, payload)
    return payload


def markdown_summary(windows, results):
    lines = [
        "# Long Window Beam Evaluation Summary",
        "",
        "Raw transcript text is intentionally omitted from this summary.",
        "",
        "## Windows",
        "",
        "| Case | Session | Window | Expected | Note |",
        "| --- | --- | ---: | --- | --- |",
    ]
    by_case = {window.case_id: window for window in windows}
    for window in windows:
        start = int(window.start_seconds)
        end = int(window.start_seconds + window.duration_seconds)
        lines.append(
            f"| {window.case_id} | {window.session} | {start}-{end}s | "
            f"{window.expected_language} | {window.note} |"
        )

    lines.extend([
        "",
        "## Results",
        "",
        "| Case | Decode | Chunks | Load | Elapsed | Words | Detected | Script | RMS | Flags |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |",
    ])
    for row in results:
        if row.get("skipped"):
            lines.append(
                f"| {row['case_id']} | -- | -- | -- | -- | -- | -- | -- | {row['skipped']} |"
            )
            continue
        script = row.get("script", {})
        script_label = (
            f"{script.get('dominant_script', '--')} "
            f"L{script.get('latin_ratio', 0):.2f}/C{script.get('cyrillic_ratio', 0):.2f}"
        )
        lines.append(
            f"| {row['case_id']} | {row['decode']} | {row.get('chunk_count', 0)} | "
            f"{row['load_ratio']:.3f}x | "
            f"{row['elapsed_seconds']:.1f}s | {row['word_count']} | "
            f"{row.get('detected_language') or '--'} | {script_label} | "
            f"{row['rms']:.5f} | {', '.join(row['flags'])} |"
        )

    lines.extend([
        "",
        "## Per-Case Delta",
        "",
        "| Case | Decode | Words delta | Load delta | Flag comparison |",
        "| --- | --- | ---: | ---: | --- |",
    ])
    for case_id in by_case:
        rows = [row for row in results if row.get("case_id") == case_id and not row.get("skipped")]
        greedy = next((row for row in rows if row.get("beam_size") is None), None)
        if not greedy:
            continue
        for beam in rows:
            if beam.get("beam_size") is None:
                continue
            word_delta = beam["word_count"] - greedy["word_count"]
            load_delta = beam["load_ratio"] - greedy["load_ratio"]
            flags = (
                f"Greedy: {', '.join(greedy['flags'])}; "
                f"{beam['decode']}: {', '.join(beam['flags'])}"
            )
            lines.append(f"| {case_id} | {beam['decode']} | {word_delta:+d} | {load_delta:+.3f}x | {flags} |")

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--windows-json", type=Path, required=True)
    parser.add_argument("--chunk-seconds", type=float, default=DEFAULT_CHUNK_SECONDS)
    parser.add_argument("--overlap-seconds", type=float, default=DEFAULT_OVERLAP_SECONDS)
    parser.add_argument(
        "--beam-sizes",
        default="none,2",
        help="Comma-separated beam sizes. Use 'none' for Greedy.",
    )
    args = parser.parse_args()

    windows = _load_windows(args.windows_json)
    beam_sizes = tuple(
        None if item.strip().lower() == "none" else int(item)
        for item in args.beam_sizes.split(",")
        if item.strip()
    )
    payload = evaluate_windows(
        windows=windows,
        sessions_dir=args.sessions_dir,
        model=args.model,
        beam_sizes=beam_sizes,
        chunk_seconds=args.chunk_seconds,
        overlap_seconds=args.overlap_seconds,
        output_dir=args.output_dir,
    )

    _write_checkpoint(args.output_dir, payload)

    print(f"Wrote {args.output_dir / 'long_window_eval.json'}")
    print(f"Wrote {args.output_dir / 'long_window_eval_summary.md'}")


if __name__ == "__main__":
    main()
