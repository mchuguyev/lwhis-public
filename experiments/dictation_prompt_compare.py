"""Replay saved Recent Recordings bundles to compare prompt formatting offline.

Example (the output contains private transcripts; keep it outside the repo):
    venv/bin/python experiments/dictation_prompt_compare.py \
        --corpus /private/tmp/saved-recordings \
        --output /private/tmp/prompt-comparison.json --repeats 2

Uses the saved model, trim and primary request options, not current app settings.
Requests run sequentially at bulk priority and stop if the server is busy before
submission. Inference is not preemptible: a new app request may still have to wait.
Punctuation counts and distance from saved ASR output are NOT accuracy scores.
Only a manually verified reference.txt provides a reference word error rate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import wave

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from asr import ASR_PRIORITY_BULK, TranscribeRequest
from asr_client import ASRClient
from asr_models import MODELS
from asr_server_process import asr_server_endpoint
from experiments.dictation_model_compare import normalize_words, word_error_rate
from live_decode import decode_mode_from_beam_size


VARIANTS = ("baseline", "period_prompt", "sentence_terms", "no_prompt")


def prompt_variant(prompt, variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    if variant == "baseline" or not prompt:
        return prompt
    if variant == "no_prompt":
        return None
    if variant == "period_prompt":
        return prompt.rstrip().rstrip(".") + "."
    return ". ".join(item.strip().rstrip(".") for item in prompt.split(",") if item.strip()) + "."


def load_case(folder):
    folder = Path(folder)
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    kwargs = metadata["primary"]["request_kwargs"]
    # Reject incomplete bundles instead of silently testing different settings.
    if "language" not in kwargs or "initial_prompt" not in kwargs:
        raise ValueError(f"Missing saved primary request settings: {folder}")
    with wave.open(str(folder / "audio.wav"), "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            raise ValueError(f"Expected mono PCM16 audio: {folder}")
        rate = wav.getframerate()
        audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if rate != metadata["sample_rate"]:
        raise ValueError(f"Sample rate mismatch: {folder}")
    trim = metadata["audio_trim"]
    start, end = trim["start_sample"], trim["end_sample"]
    if not 0 <= start < end <= len(audio) or trim["original_samples"] != len(audio):
        raise ValueError(f"Invalid saved trim: {folder}")
    audio = audio[start:end].copy()
    reference_path = folder / "reference.txt"
    return {
        "name": folder.name,
        "audio": audio,
        "sample_rate": rate,
        "metadata": metadata,
        "audio_sha256": hashlib.sha256(audio.tobytes()).hexdigest(),
        "reference": reference_path.read_text(encoding="utf-8").strip() if reference_path.exists() else None,
    }


def build_request(case, variant):
    options = dict(case["metadata"]["primary"]["request_kwargs"])
    language = options.pop("language")
    prompt = prompt_variant(options.pop("initial_prompt"), variant)
    beam = options.pop("beam_size", None)
    if beam not in (None, 2, 3, 5):
        raise ValueError(f"Unsupported saved beam size: {beam}")
    return TranscribeRequest(
        audio=case["audio"], sample_rate=case["sample_rate"],
        model_repo=MODELS[case["metadata"]["model_key"]],
        language=language, initial_prompt=prompt,
        decode_mode=decode_mode_from_beam_size(beam),
        priority=ASR_PRIORITY_BULK, options=options,
    )


def text_metrics(text):
    words = normalize_words(text)
    # This is a review flag, not a production filter: legitimate repetition exists.
    repeated_tail_words = max(
        (size for size in range(4, min(20, len(words) // 2) + 1)
         if words[-size:] == words[-2 * size:-size]), default=0,
    )
    return {
        "words": len(words),
        "periods": text.count("."),
        "commas": text.count(","),
        "questions": text.count("?"),
        "exclamations": text.count("!"),
        "max_words_between_sentence_marks": max(
            (len(normalize_words(part)) for part in re.split(r"[.!?\u2026]+", text)), default=0,
        ),
        "repeated_tail_words_review_flag": repeated_tail_words,
    }


def result_row(case, variant, repeat, request, result, elapsed):
    text = str(result.get("text") or "").strip()
    original = str(case["metadata"]["primary"]["result"].get("text") or "").strip()
    row = {
        "case": case["name"], "variant": variant, "repeat": repeat,
        "elapsed_seconds": elapsed, "timing": result.get("_server_timing", {}),
        "metrics": text_metrics(text),
        "word_edit_rate_vs_saved_output_not_accuracy": word_error_rate(original, text),
        "request": {"model_repo": request.model_repo, "language": request.language,
                    "initial_prompt": request.initial_prompt, "decode_mode": request.decode_mode,
                    "options": request.options, "priority": request.priority},
        "result": result,
    }
    if case["reference"] is not None:
        row["reference_word_error_rate"] = word_error_rate(case["reference"], text)
    return row


def run_comparison(cases, *, variants, repeats, output, client, on_result=None):
    variants = tuple(variants)
    if repeats < 1 or not variants or variants[0] != "baseline":
        raise ValueError("At least one repeat and a baseline-first variant list are required")
    if len(set(variants)) != len(variants) or any(variant not in VARIANTS for variant in variants):
        raise ValueError("Variants must be unique and supported")
    cases = list(cases)
    if not cases:
        raise ValueError("No cases found")
    # Validate all requests before the first inference or report write.
    for case in cases:
        for variant in variants:
            build_request(case, variant)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8"):
        pass
    payload = {
        "schema_version": 1, "complete": False,
        "notes": ["Saved PCM16 audio is not bit-identical to the original float32 capture.",
                  "Saved ASR output is a comparison anchor, not ground truth.",
                  "Review punctuation placement, changed words and tails; counts alone cannot pass a variant.",
                  "Compare processing_seconds separately from queue time; initial runs may be cold."],
        "variants": list(variants), "repeats": repeats,
        "cases": [{"name": case["name"], "audio_sha256": case["audio_sha256"],
                   "duration_seconds": len(case["audio"]) / case["sample_rate"],
                   "metadata": case["metadata"], "reference": case["reference"]} for case in cases],
        "results": [],
    }

    def checkpoint():
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)

    checkpoint()
    try:
        for repeat in range(1, repeats + 1):
            # Reverse each second block so baseline is not always the cold run.
            ordered = variants if repeat % 2 else tuple(reversed(variants))
            for case in cases:
                for variant in ordered:
                    health = client.health()
                    scheduler = health["scheduler"]
                    if scheduler["running"] or scheduler["pending"] or scheduler["closed"]:
                        raise RuntimeError("ASR is busy or closed; no further diagnostic request submitted")
                    if "server_runtime" not in payload:
                        payload["server_runtime"] = health.get("runtime")
                    elif payload["server_runtime"] != health.get("runtime"):
                        raise RuntimeError("ASR restarted during comparison; start a new report")
                    request = build_request(case, variant)
                    started = time.perf_counter()
                    result = client.transcribe(request)
                    row = result_row(case, variant, repeat, request, result, time.perf_counter() - started)
                    payload["results"].append(row)
                    checkpoint()
                    if on_result:
                        on_result({key: row[key] for key in ("case", "variant", "repeat", "timing", "metrics")})
        payload["complete"] = True
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        checkpoint()
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", default="baseline,period_prompt,sentence_terms")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--endpoint", default=None)
    args = parser.parse_args(argv)
    cases = [load_case(folder) for folder in sorted(args.corpus.iterdir())
             if folder.is_dir() and (folder / "metadata.json").exists()]
    client = ASRClient(args.endpoint or asr_server_endpoint(), timeout=180)
    try:
        run_comparison(cases, variants=args.variants.split(","), repeats=args.repeats,
                       output=args.output, client=client,
                       on_result=lambda row: print(json.dumps(row), flush=True))
    finally:
        client.close()


if __name__ == "__main__":
    main()
