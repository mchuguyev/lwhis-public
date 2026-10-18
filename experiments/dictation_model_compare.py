"""Compare dictation ASR models on saved debug captures or audio files.

The script is intentionally local and server-backed: it sends the same audio to
the running LWhis ASR server so measurements match the app path closely.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import statistics
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from asr import ASR_PRIORITY_HIGH, TranscribeRequest
from asr_client import ASRClient
from asr_models import MODELS
from asr_server_process import asr_server_endpoint, ensure_asr_server_running
from dictation_debug import default_dictation_debug_root
from dictation_quality import dictation_transcribe_options
from live_decode import LIVE_DECODE_BEAM_3


@dataclass(frozen=True)
class DictationCompareCase:
    name: str
    audio_path: Path
    metadata_path: Path | None = None
    sample_rate: int | None = None
    duration_seconds: float | None = None
    language: str | None = None
    initial_prompt: str | None = None
    reference_text: str | None = None
    reference_source: str | None = None


def _load_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _wav_duration_seconds(path):
    try:
        with wave.open(str(path), "rb") as wav:
            return wav.getnframes() / float(wav.getframerate())
    except Exception:
        return None


def _metadata_case(folder, *, use_metadata_text_as_reference=False):
    audio_path = folder / "audio.wav"
    if not audio_path.exists():
        return None
    metadata_path = folder / "metadata.json"
    metadata = _load_json(metadata_path) if metadata_path.exists() else {}
    reference_path = folder / "reference.txt"
    reference_text = None
    reference_source = None
    if reference_path.exists():
        reference_text = reference_path.read_text(encoding="utf-8").strip()
        reference_source = str(reference_path)
    elif use_metadata_text_as_reference and metadata.get("text"):
        reference_text = str(metadata.get("text") or "").strip()
        reference_source = "metadata.text"
    transcribe_kwargs = metadata.get("transcribe_kwargs") or {}
    return DictationCompareCase(
        name=folder.name,
        audio_path=audio_path,
        metadata_path=metadata_path if metadata_path.exists() else None,
        sample_rate=metadata.get("sample_rate"),
        duration_seconds=metadata.get("duration_seconds") or _wav_duration_seconds(audio_path),
        language=transcribe_kwargs.get("language"),
        initial_prompt=transcribe_kwargs.get("initial_prompt"),
        reference_text=reference_text,
        reference_source=reference_source,
    )


def discover_debug_cases(root, *, limit=None, use_metadata_text_as_reference=False):
    root = Path(root).expanduser()
    if not root.exists():
        return []
    cases = []
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        case = _metadata_case(
            folder,
            use_metadata_text_as_reference=use_metadata_text_as_reference,
        )
        if case is not None:
            cases.append(case)
    if limit is not None:
        cases = cases[-max(0, int(limit)) :]
    return cases


def audio_file_case(path):
    path = Path(path).expanduser()
    metadata_path = path.with_name("metadata.json")
    metadata = _load_json(metadata_path) if metadata_path.exists() else {}
    transcribe_kwargs = metadata.get("transcribe_kwargs") or {}
    reference_path = path.with_name("reference.txt")
    reference_text = (
        reference_path.read_text(encoding="utf-8").strip()
        if reference_path.exists()
        else None
    )
    return DictationCompareCase(
        name=path.stem,
        audio_path=path,
        metadata_path=metadata_path if metadata_path.exists() else None,
        sample_rate=metadata.get("sample_rate"),
        duration_seconds=metadata.get("duration_seconds") or _wav_duration_seconds(path),
        language=transcribe_kwargs.get("language"),
        initial_prompt=transcribe_kwargs.get("initial_prompt"),
        reference_text=reference_text,
        reference_source=str(reference_path) if reference_text is not None else None,
    )


def normalize_words(text):
    return re.findall(r"[^\W_]+(?:['\u2019][^\W_]+)*", str(text or "").casefold())


def word_error_rate(reference, hypothesis):
    reference_words = normalize_words(reference)
    hypothesis_words = normalize_words(hypothesis)
    if not reference_words:
        return 0.0 if not hypothesis_words else 1.0
    previous = list(range(len(hypothesis_words) + 1))
    for i, reference_word in enumerate(reference_words, start=1):
        current = [i]
        for j, hypothesis_word in enumerate(hypothesis_words, start=1):
            substitution = previous[j - 1] + (reference_word != hypothesis_word)
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            current.append(min(substitution, insertion, deletion))
        previous = current
    return previous[-1] / float(len(reference_words))


def text_similarity(left, right):
    left_text = " ".join(str(left or "").split())
    right_text = " ".join(str(right or "").split())
    return difflib.SequenceMatcher(None, left_text, right_text).ratio()


def _resolve_model(item):
    key = item.strip()
    if key in MODELS:
        return key, MODELS[key]
    return key, key


def _effective_language(case, override):
    if override == "auto":
        return None
    if override:
        return override
    return case.language


def _transcribe_case(client, case, *, model_key, model_repo, decode_mode, language):
    request = TranscribeRequest(
        audio=str(case.audio_path),
        model_repo=model_repo,
        sample_rate=case.sample_rate,
        language=language,
        decode_mode=decode_mode,
        initial_prompt=case.initial_prompt,
        priority=ASR_PRIORITY_HIGH,
        options=dictation_transcribe_options(),
    )
    started = time.perf_counter()
    result = client.transcribe(request)
    elapsed_seconds = time.perf_counter() - started
    text = " ".join(str(result.get("text") or "").split())
    row = {
        "model_key": model_key,
        "model_repo": model_repo,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "language": result.get("language"),
        "text": text,
        "segments_count": len(result.get("segments") or []),
    }
    if case.reference_text is not None:
        row["reference_similarity"] = round(text_similarity(case.reference_text, text), 4)
        row["word_error_rate"] = round(word_error_rate(case.reference_text, text), 4)
    return row


def _summarize(cases):
    by_model = {}
    for case in cases:
        for row in case.get("results") or []:
            by_model.setdefault(row["model_key"], []).append(row)
    summary = {"models": {}}
    for model_key, rows in by_model.items():
        elapsed = [row["elapsed_seconds"] for row in rows]
        model_summary = {
            "count": len(rows),
            "elapsed_avg_seconds": round(statistics.mean(elapsed), 3),
            "elapsed_min_seconds": round(min(elapsed), 3),
            "elapsed_max_seconds": round(max(elapsed), 3),
        }
        wers = [row["word_error_rate"] for row in rows if "word_error_rate" in row]
        if wers:
            model_summary["word_error_rate_avg"] = round(statistics.mean(wers), 4)
        summary["models"][model_key] = model_summary
    return summary


def run_comparison(
    *,
    cases,
    models,
    decode_mode=LIVE_DECODE_BEAM_3,
    language_override=None,
    endpoint=None,
    start_server=True,
):
    if start_server:
        ensure_asr_server_running()
    client = ASRClient(endpoint or asr_server_endpoint())
    resolved_models = [_resolve_model(item) for item in models]
    output_cases = []
    for case in cases:
        case_payload = {
            "name": case.name,
            "audio_path": str(case.audio_path),
            "duration_seconds": case.duration_seconds,
            "language": _effective_language(case, language_override),
            "reference_source": case.reference_source,
            "reference_text": case.reference_text,
            "results": [],
        }
        for model_key, model_repo in resolved_models:
            case_payload["results"].append(
                _transcribe_case(
                    client,
                    case,
                    model_key=model_key,
                    model_repo=model_repo,
                    decode_mode=decode_mode,
                    language=case_payload["language"],
                )
            )
        if len(case_payload["results"]) >= 2:
            left, right = case_payload["results"][:2]
            case_payload["first_two_model_similarity"] = round(
                text_similarity(left["text"], right["text"]),
                4,
            )
        output_cases.append(case_payload)
    return {
        "decode_mode": decode_mode,
        "options": dictation_transcribe_options(),
        "models": [{"key": key, "repo": repo} for key, repo in resolved_models],
        "cases": output_cases,
        "summary": _summarize(output_cases),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--debug-root",
        type=Path,
        default=default_dictation_debug_root(),
        help="Directory containing legacy debug capture folders with audio.wav files.",
    )
    parser.add_argument("--audio", type=Path, action="append", default=[])
    parser.add_argument("--models", default="turbo,large-v3")
    parser.add_argument("--decode-mode", default=LIVE_DECODE_BEAM_3)
    parser.add_argument("--language", default=None, help="Use 'auto' for language detection.")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--endpoint", default=None)
    parser.add_argument("--no-start-server", action="store_true")
    parser.add_argument(
        "--use-metadata-text-as-reference",
        action="store_true",
        help="Treat saved app output as reference when reference.txt is absent.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    cases = [
        audio_file_case(path)
        for path in args.audio
    ]
    if not cases:
        cases = discover_debug_cases(
            args.debug_root,
            limit=args.limit,
            use_metadata_text_as_reference=args.use_metadata_text_as_reference,
        )
    if not cases:
        raise SystemExit(
            "No cases found. Extract audio.wav from Settings > Reveal Last Dictation, "
            "then pass --audio /path/to/audio.wav."
        )

    payload = run_comparison(
        cases=cases,
        models=[item for item in args.models.split(",") if item.strip()],
        decode_mode=args.decode_mode,
        language_override=args.language,
        endpoint=args.endpoint,
        start_server=not args.no_start_server,
    )
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
