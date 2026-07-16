"""Language mode helpers for ordinary dictation."""

DICTATION_LANGUAGE_ENGLISH = "english"
DICTATION_LANGUAGE_ENGLISH_RUSSIAN = "english_russian"
DICTATION_FALLBACK_LANGUAGE_ENGLISH = "en"
DICTATION_FALLBACK_LANGUAGE_RUSSIAN = "ru"


def dictation_language_mode_for_shift(shift_pressed):
    if bool(shift_pressed):
        return DICTATION_LANGUAGE_ENGLISH_RUSSIAN
    return DICTATION_LANGUAGE_ENGLISH


def dictation_asr_language(language_mode):
    if language_mode == DICTATION_LANGUAGE_ENGLISH_RUSSIAN:
        return None
    return "en"


def dictation_allowed_result_languages(language_mode):
    if language_mode == DICTATION_LANGUAGE_ENGLISH_RUSSIAN:
        return {"en", "ru"}
    return {"en"}


def dictation_language_flag(language_mode):
    if language_mode == DICTATION_LANGUAGE_ENGLISH_RUSSIAN:
        return "🇺🇸🇷🇺"
    return "🇺🇸"


def dictation_result_language(result):
    value = str((result or {}).get("language") or "").strip().lower()
    if not value:
        return ""
    aliases = {
        "english": "en",
        "russian": "ru",
        "ukrainian": "uk",
    }
    return aliases.get(value, value.split("-")[0].split("_")[0])


def dictation_fallback_asr_language(language_mode, result, *, text=None):
    if language_mode != DICTATION_LANGUAGE_ENGLISH_RUSSIAN:
        return None
    language = dictation_result_language(result)
    if not language or language in dictation_allowed_result_languages(language_mode):
        return None
    source_text = text if text is not None else (result or {}).get("text", "")
    if not str(source_text or "").strip():
        return None
    return _fallback_language_for_disallowed_result(language, source_text)


def _fallback_language_for_disallowed_result(language, text):
    latin, cyrillic = _latin_cyrillic_counts(text)
    if latin > cyrillic:
        return DICTATION_FALLBACK_LANGUAGE_ENGLISH
    if cyrillic > 0:
        return DICTATION_FALLBACK_LANGUAGE_RUSSIAN
    if language in {"uk", "ua", "be"}:
        return DICTATION_FALLBACK_LANGUAGE_RUSSIAN
    return DICTATION_FALLBACK_LANGUAGE_ENGLISH


def _latin_cyrillic_counts(text):
    latin = 0
    cyrillic = 0
    for char in str(text or ""):
        code = ord(char)
        if 0x0041 <= code <= 0x005A or 0x0061 <= code <= 0x007A:
            latin += 1
        elif 0x0400 <= code <= 0x04FF:
            cyrillic += 1
    return latin, cyrillic
