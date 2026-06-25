"""Shared ASR audio/result filtering helpers."""

import re
import unicodedata

import numpy as np


SILENCE_RMS_THRESHOLD = 0.003
SILENCE_PEAK_THRESHOLD = 0.02
LOW_CONFIDENCE_AUDIO_RMS_THRESHOLD = 0.006
LOW_CONFIDENCE_AUDIO_PEAK_THRESHOLD = 0.03
SPARSE_AUDIO_ACTIVITY_RMS_THRESHOLD = 0.010
SPARSE_AUDIO_ACTIVITY_RATIO_THRESHOLD = 0.12
SPEECH_ACTIVITY_FRAME_SECONDS = 0.25
MIN_SPEECH_ACTIVITY_SECONDS = 0.5
MIN_SHORT_CHUNK_SPEECH_ACTIVITY_SECONDS = 0.25
MIN_SPEECH_ACTIVITY_RATIO = 0.18
NO_SPEECH_REJECT_THRESHOLD = 0.75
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


def audio_rms(audio):
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr * arr)))


def is_silent_audio(audio):
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return True
    peak = float(np.max(np.abs(arr)))
    return audio_rms(arr) < SILENCE_RMS_THRESHOLD and peak < SILENCE_PEAK_THRESHOLD


def is_low_confidence_audio(audio):
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return True
    peak = float(np.max(np.abs(arr)))
    return (
        audio_rms(arr) < LOW_CONFIDENCE_AUDIO_RMS_THRESHOLD
        and peak < LOW_CONFIDENCE_AUDIO_PEAK_THRESHOLD
    )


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


def normalize_transcript_text(text):
    clean = " ".join((text or "").lower().strip().split())
    return clean.strip(".,!?…:; ")


def speech_activity_ratio(audio, *, sample_rate=16000, frame_seconds=0.25):
    active_seconds, total_seconds = speech_activity_seconds(
        audio,
        sample_rate=sample_rate,
        frame_seconds=frame_seconds,
    )
    if total_seconds <= 0:
        return 0.0
    return active_seconds / total_seconds


def speech_activity_seconds(audio, *, sample_rate=16000, frame_seconds=SPEECH_ACTIVITY_FRAME_SECONDS):
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0, 0.0
    frame_size = max(1, int(sample_rate * frame_seconds))
    total_seconds = arr.size / float(sample_rate)
    active_seconds = 0.0
    for start in range(0, arr.size, frame_size):
        frame = arr[start:start + frame_size]
        if frame.size == 0:
            continue
        if audio_rms(frame) >= SPARSE_AUDIO_ACTIVITY_RMS_THRESHOLD:
            active_seconds += frame.size / float(sample_rate)
    return active_seconds, total_seconds


def has_sufficient_speech_activity(audio, *, sample_rate=16000):
    if is_silent_audio(audio):
        return False
    active_seconds, total_seconds = speech_activity_seconds(audio, sample_rate=sample_rate)
    if total_seconds <= 0:
        return False
    required_seconds = (
        MIN_SHORT_CHUNK_SPEECH_ACTIVITY_SECONDS
        if total_seconds < 2.0
        else MIN_SPEECH_ACTIVITY_SECONDS
    )
    return (
        active_seconds >= required_seconds
        and active_seconds / total_seconds >= MIN_SPEECH_ACTIVITY_RATIO
    )


def should_keep_text(text):
    clean = (text or "").strip()
    if not clean:
        return False
    return clean.upper() not in {"[SILENCE]", "[BLANK_AUDIO]"}


def _safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _result_language_code(result):
    value = str((result or {}).get("language") or "").strip().lower()
    if not value:
        return ""
    aliases = {
        "english": "en",
        "russian": "ru",
        "\u0440\u0443\u0441\u0441\u043a\u0438\u0439": "ru",
    }
    return aliases.get(value, value.split("-")[0].split("_")[0])


def should_keep_result(result, text=None, audio=None, allowed_languages=None):
    clean = (text if text is not None else result.get("text", "")).strip()
    if not should_keep_text(clean):
        return False
    if allowed_languages:
        language = _result_language_code(result)
        if language and language not in allowed_languages:
            return False
    if audio is not None:
        activity_ratio = speech_activity_ratio(audio)
        if (
            len(normalize_transcript_text(clean).split()) >= 12
            and activity_ratio < SPARSE_AUDIO_ACTIVITY_RATIO_THRESHOLD
        ):
            return False
    segments = result.get("segments") or []
    text_segments = [
        segment
        for segment in segments
        if str(segment.get("text", "")).strip()
    ]
    if not text_segments:
        if audio is not None and is_low_confidence_audio(audio):
            return False
        return True
    known_no_speech = [
        _safe_float(segment.get("no_speech_prob"))
        for segment in text_segments
    ]
    known_no_speech = [value for value in known_no_speech if value is not None]
    if len(known_no_speech) != len(text_segments):
        if audio is not None and is_low_confidence_audio(audio):
            return False
        return True
    return not all(value >= NO_SPEECH_REJECT_THRESHOLD for value in known_no_speech)
