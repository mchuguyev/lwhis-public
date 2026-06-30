"""Language mode helpers for ordinary dictation."""

DICTATION_LANGUAGE_ENGLISH = "english"
DICTATION_LANGUAGE_ENGLISH_RUSSIAN = "english_russian"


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
