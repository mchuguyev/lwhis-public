"""ASR prompt glossary helpers shared by Dictation and Live."""

from asr_result_filter import is_low_information_unit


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


def build_initial_prompt(terms):
    clean = [
        term
        for term in normalize_glossary(",".join(terms))
        if not is_low_information_unit(term)
    ]
    if not clean:
        return None
    return f"Use these domain terms when appropriate: {', '.join(clean)}."
