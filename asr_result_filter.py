"""Shared ASR audio/result filtering helpers."""

import re
import unicodedata

from asr_audio_filter import (
    ASR_AUDIO_PROFILE_DICTATION,
    ASR_AUDIO_PROFILE_LIVE,
    DEFAULT_ASR_AUDIO_PROFILE,
    LOW_CONFIDENCE_AUDIO_PEAK_THRESHOLD,
    LOW_CONFIDENCE_AUDIO_RMS_THRESHOLD,
    MIN_SHORT_CHUNK_SPEECH_ACTIVITY_SECONDS,
    MIN_SPEECH_ACTIVITY_RATIO,
    MIN_SPEECH_ACTIVITY_SECONDS,
    NO_SPEECH_REJECT_THRESHOLD,
    REPEATED_TRANSCRIPT_TAIL_MAX_UNIT_WORDS,
    REPEATED_TRANSCRIPT_TAIL_MIN_REPEATS,
    REPEATED_TRANSCRIPT_TAIL_MIN_UNIT_CHARS,
    SILENCE_PEAK_THRESHOLD,
    SILENCE_RMS_THRESHOLD,
    SPARSE_AUDIO_ACTIVITY_RATIO_THRESHOLD,
    SPARSE_AUDIO_ACTIVITY_RMS_THRESHOLD,
    SPEECH_ACTIVITY_BAND_FILTER_ORDER,
    SPEECH_ACTIVITY_BAND_HIGH_HZ,
    SPEECH_ACTIVITY_BAND_LOW_HZ,
    SPEECH_ACTIVITY_FRAME_SECONDS,
    ASRAudioQualityProfile,
    RepeatedTranscriptTailTrimResult,
    audio_quality_profile,
    audio_rms,
    has_sufficient_speech_activity,
    is_low_confidence_audio,
    is_silent_audio,
    normalize_transcript_text,
    should_keep_result,
    result_after_segment_trim,
    should_keep_text,
    speech_activity_ratio,
    speech_activity_seconds,
    trailing_transcript_segment_trim_metadata,
    repeated_transcript_tail_trim_metadata,
    trim_trailing_unsupported_segment,
    trim_repeated_transcript_tail,
)


_STRIP_PUNCT_RE = re.compile(r"^[\W_]+|[\W_]+$", re.UNICODE)
_INNER_PUNCT_RE = re.compile(r"[^\w\s]+", re.UNICODE)
_SHORT_ACRONYM_RE = re.compile(r"^[A-Z\u0410-\u042F\u0401]{2,5}$")
_SAFE_SHORT_ANSWERS = {
    "ok",
    "okay",
    "yes",
    "yeah",
    "yep",
    "no",
    "nope",
    "sure",
    "\u0434\u0430",
    "\u043d\u0435\u0442",
    "\u0430\u0433\u0430",
    "\u0443\u0433\u0443",
    "\u043e\u043a",
}
_LOW_INFORMATION_WORDS = {
    "uh",
    "um",
    "mm",
    "\u043c\u043c",
    "\u044d\u044d",
    "\u0447\u0447",
    "\u044b\u044b",
}

def normalize_for_dedupe(text):
    value = unicodedata.normalize("NFKC", str(text or "")).casefold()
    value = _INNER_PUNCT_RE.sub(" ", value)
    value = " ".join(value.split())
    return _STRIP_PUNCT_RE.sub("", value).strip()


def is_low_information_unit(text):
    normalized = normalize_for_dedupe(text)
    if not normalized:
        return True
    original_compact = _INNER_PUNCT_RE.sub(
        "",
        unicodedata.normalize("NFKC", str(text or "")).strip(),
    )
    if _SHORT_ACRONYM_RE.match(original_compact):
        return False
    if normalized in _SAFE_SHORT_ANSWERS:
        return False
    if normalized in _LOW_INFORMATION_WORDS:
        return True
    compact = normalized.replace(" ", "")
    if len(compact) <= 2 and len(set(compact)) <= 1:
        return True
    tokens = normalized.split()
    return len(tokens) == 1 and len(tokens[0]) <= 2 and tokens[0] not in _SAFE_SHORT_ANSWERS
