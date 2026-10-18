"""ASR prompt and glossary helpers."""

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

from asr_result_filter import is_low_information_unit


_WORD_RE = re.compile(r"\w+", re.UNICODE)
_GLOSSARY_CORRECTION_MAX_WORDS = 4
_GLOSSARY_CORRECTION_MIN_FUZZY_CHARS = 5
_GLOSSARY_CORRECTION_FUZZY_RATIO = 0.92


@dataclass(frozen=True)
class GlossaryCorrection:
    source: str
    replacement: str
    start: int
    end: int
    reason: str


@dataclass(frozen=True)
class GlossaryCorrectionResult:
    text: str
    corrections: tuple[GlossaryCorrection, ...]


def normalize_glossary(value):
    raw = (value or "").replace("\n", ",").split(",")
    result = []
    seen = set()
    for item in raw:
        clean = " ".join(item.strip().split())
        key = clean.lower()
        if clean and key not in seen:
            result.append(clean)
            seen.add(key)
    return result


def build_initial_prompt(terms, *, prompt_style=None):
    clean = [
        term
        for term in normalize_glossary(",".join(terms))
        if not is_low_information_unit(term)
    ]
    if not clean:
        return None
    if prompt_style == "sentence_terms":
        return ". ".join(term.rstrip(".") for term in clean) + "."
    if prompt_style == "terms":
        return ", ".join(clean)
    return f"Use these domain terms when appropriate: {', '.join(clean)}."


def _compact_glossary_key(value):
    normalized = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return "".join(_WORD_RE.findall(normalized))


def _word_count(value):
    return len(_WORD_RE.findall(str(value or "")))


def _glossary_specs(terms):
    specs = []
    for term in normalize_glossary(",".join(terms or [])):
        if is_low_information_unit(term):
            continue
        key = _compact_glossary_key(term)
        if len(key) < 2:
            continue
        specs.append(
            {
                "term": term,
                "key": key,
                "words": max(1, _word_count(term)),
            }
        )
    specs.sort(key=lambda spec: (len(spec["key"]), spec["words"]), reverse=True)
    return specs


def _glossary_match(candidate, span_words, specs, *, fuzzy_ratio):
    candidate_key = _compact_glossary_key(candidate)
    if not candidate_key:
        return None
    best = None
    for spec in specs:
        allowed_words = min(
            _GLOSSARY_CORRECTION_MAX_WORDS,
            max(2, int(spec["words"]) + 2),
        )
        if span_words > allowed_words:
            continue
        score = 0.0
        reason = ""
        if candidate_key == spec["key"]:
            score = 1.0
            reason = "normalized"
        elif (
            len(spec["key"]) >= _GLOSSARY_CORRECTION_MIN_FUZZY_CHARS
            and len(candidate_key) >= _GLOSSARY_CORRECTION_MIN_FUZZY_CHARS
        ):
            length_delta = abs(len(candidate_key) - len(spec["key"]))
            max_delta = max(1, int(round(len(spec["key"]) * 0.25)))
            if length_delta <= max_delta:
                ratio = SequenceMatcher(None, candidate_key, spec["key"]).ratio()
                if ratio >= fuzzy_ratio:
                    score = ratio
                    reason = f"near_match:{ratio:.2f}"
        if score <= 0.0:
            continue
        if best is None or score > best["score"] or (
            score == best["score"] and len(spec["key"]) > len(best["key"])
        ):
            best = {
                "term": spec["term"],
                "key": spec["key"],
                "score": score,
                "reason": reason,
            }
    return best


def apply_glossary_corrections(
    text,
    terms,
    *,
    max_span_words=_GLOSSARY_CORRECTION_MAX_WORDS,
    fuzzy_ratio=_GLOSSARY_CORRECTION_FUZZY_RATIO,
):
    value = str(text or "")
    specs = _glossary_specs(terms)
    if not value or not specs:
        return GlossaryCorrectionResult(value, ())

    words = list(_WORD_RE.finditer(value))
    if not words:
        return GlossaryCorrectionResult(value, ())

    output = []
    corrections = []
    cursor = 0
    index = 0
    while index < len(words):
        if words[index].start() < cursor:
            index += 1
            continue

        best = None
        upper = min(len(words), index + int(max_span_words))
        for end_index in range(upper - 1, index - 1, -1):
            start = words[index].start()
            end = words[end_index].end()
            candidate = value[start:end]
            match = _glossary_match(
                candidate,
                end_index - index + 1,
                specs,
                fuzzy_ratio=float(fuzzy_ratio),
            )
            if match is None or candidate == match["term"]:
                continue
            best = {
                "start": start,
                "end": end,
                "end_index": end_index,
                "source": candidate,
                "replacement": match["term"],
                "reason": match["reason"],
            }
            break

        if best is None:
            index += 1
            continue

        output.append(value[cursor:best["start"]])
        output.append(best["replacement"])
        corrections.append(
            GlossaryCorrection(
                source=best["source"],
                replacement=best["replacement"],
                start=best["start"],
                end=best["end"],
                reason=best["reason"],
            )
        )
        cursor = best["end"]
        index = best["end_index"] + 1

    if not corrections:
        return GlossaryCorrectionResult(value, ())

    output.append(value[cursor:])
    return GlossaryCorrectionResult(text="".join(output), corrections=tuple(corrections))
