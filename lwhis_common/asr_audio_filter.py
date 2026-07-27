"""Shared ASR audio and result filtering helpers."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import signal


ASR_AUDIO_PROFILE_DICTATION = "dictation"
ASR_AUDIO_PROFILE_LIVE = "live"
DEFAULT_ASR_AUDIO_PROFILE = ASR_AUDIO_PROFILE_DICTATION

__all__ = (
    "ASR_AUDIO_PROFILE_DICTATION",
    "ASR_AUDIO_PROFILE_LIVE",
    "DEFAULT_ASR_AUDIO_PROFILE",
    "LOW_CONFIDENCE_AUDIO_PEAK_THRESHOLD",
    "LOW_CONFIDENCE_AUDIO_RMS_THRESHOLD",
    "MAX_TRANSCRIPT_WORDS_PER_ACTIVE_SECOND",
    "MAX_TRANSCRIPT_WORDS_PER_TOTAL_SECOND",
    "MIN_SHORT_CHUNK_SPEECH_ACTIVITY_SECONDS",
    "MIN_SPEECH_ACTIVITY_RATIO",
    "MIN_SPEECH_ACTIVITY_SECONDS",
    "NO_SPEECH_REJECT_THRESHOLD",
    "SILENCE_PEAK_THRESHOLD",
    "SILENCE_RMS_THRESHOLD",
    "SPARSE_AUDIO_ACTIVITY_RATIO_THRESHOLD",
    "SPARSE_AUDIO_ACTIVITY_RMS_THRESHOLD",
    "SPEECH_ACTIVITY_BAND_FILTER_ORDER",
    "SPEECH_ACTIVITY_BAND_HIGH_HZ",
    "SPEECH_ACTIVITY_BAND_LOW_HZ",
    "SPEECH_ACTIVITY_FRAME_SECONDS",
    "ASRAudioQualityProfile",
    "audio_quality_profile",
    "audio_rms",
    "has_sufficient_speech_activity",
    "is_low_confidence_audio",
    "is_silent_audio",
    "normalize_transcript_text",
    "should_keep_result",
    "should_keep_text",
    "speech_activity_ratio",
    "speech_activity_seconds",
    "speech_activity_supports_transcript_text",
    "transcript_word_count",
)

SILENCE_RMS_THRESHOLD = 0.003
SILENCE_PEAK_THRESHOLD = 0.02
LOW_CONFIDENCE_AUDIO_RMS_THRESHOLD = 0.006
LOW_CONFIDENCE_AUDIO_PEAK_THRESHOLD = 0.03
SPARSE_AUDIO_ACTIVITY_RMS_THRESHOLD = 0.010
SPARSE_AUDIO_ACTIVITY_RATIO_THRESHOLD = 0.12
MAX_TRANSCRIPT_WORDS_PER_ACTIVE_SECOND = 6.0
MAX_TRANSCRIPT_WORDS_PER_TOTAL_SECOND = 6.0
SPEECH_ACTIVITY_BAND_LOW_HZ = 120.0
SPEECH_ACTIVITY_BAND_HIGH_HZ = 3800.0
SPEECH_ACTIVITY_BAND_FILTER_ORDER = 4
SPEECH_ACTIVITY_FRAME_SECONDS = 0.25
MIN_SPEECH_ACTIVITY_SECONDS = 0.5
MIN_SHORT_CHUNK_SPEECH_ACTIVITY_SECONDS = 0.25
MIN_SPEECH_ACTIVITY_RATIO = 0.18
NO_SPEECH_REJECT_THRESHOLD = 0.75


@dataclass(frozen=True)
class ASRAudioQualityProfile:
    name: str
    min_speech_activity_seconds: float
    min_short_chunk_speech_activity_seconds: float
    min_speech_activity_ratio: float = MIN_SPEECH_ACTIVITY_RATIO
    use_speech_band: bool = True


_PROFILE_CONFIGS = {
    ASR_AUDIO_PROFILE_DICTATION: ASRAudioQualityProfile(
        name=ASR_AUDIO_PROFILE_DICTATION,
        min_speech_activity_seconds=0.5,
        min_short_chunk_speech_activity_seconds=0.25,
    ),
    ASR_AUDIO_PROFILE_LIVE: ASRAudioQualityProfile(
        name=ASR_AUDIO_PROFILE_LIVE,
        min_speech_activity_seconds=1.5,
        min_short_chunk_speech_activity_seconds=0.5,
    ),
}


def audio_quality_profile(profile=None):
    if isinstance(profile, ASRAudioQualityProfile):
        return profile
    key = DEFAULT_ASR_AUDIO_PROFILE if profile is None else str(profile)
    try:
        return _PROFILE_CONFIGS[key]
    except KeyError as exc:
        raise ValueError(f"Unknown ASR audio quality profile: {key}") from exc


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


def normalize_transcript_text(text):
    clean = " ".join((text or "").lower().strip().split())
    return clean.strip(".,!?\u2026:; ")


@lru_cache(maxsize=8)
def _speech_activity_filter(sample_rate):
    try:
        rate = float(sample_rate)
    except (TypeError, ValueError):
        return None
    nyquist = rate / 2.0
    high = min(SPEECH_ACTIVITY_BAND_HIGH_HZ, nyquist * 0.95)
    low = SPEECH_ACTIVITY_BAND_LOW_HZ
    if low <= 0.0 or high <= low:
        return None
    return signal.butter(
        SPEECH_ACTIVITY_BAND_FILTER_ORDER,
        [low, high],
        btype="bandpass",
        fs=rate,
        output="sos",
    )


def _speech_activity_audio(audio, *, sample_rate, profile):
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    config = audio_quality_profile(profile)
    if not config.use_speech_band:
        return arr
    sos = _speech_activity_filter(int(sample_rate or 0))
    if sos is None:
        return arr
    return signal.sosfilt(sos, arr).astype(np.float32, copy=False)


def speech_activity_seconds(
    audio,
    *,
    sample_rate=16000,
    frame_seconds=SPEECH_ACTIVITY_FRAME_SECONDS,
    profile=DEFAULT_ASR_AUDIO_PROFILE,
):
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0, 0.0
    activity_audio = _speech_activity_audio(
        arr,
        sample_rate=sample_rate,
        profile=profile,
    )
    frame_size = max(1, int(sample_rate * frame_seconds))
    total_seconds = arr.size / float(sample_rate)
    active_seconds = 0.0
    for start in range(0, activity_audio.size, frame_size):
        frame = activity_audio[start:start + frame_size]
        if frame.size == 0:
            continue
        if audio_rms(frame) >= SPARSE_AUDIO_ACTIVITY_RMS_THRESHOLD:
            active_seconds += frame.size / float(sample_rate)
    return active_seconds, total_seconds


def speech_activity_ratio(
    audio,
    *,
    sample_rate=16000,
    frame_seconds=SPEECH_ACTIVITY_FRAME_SECONDS,
    profile=DEFAULT_ASR_AUDIO_PROFILE,
):
    active_seconds, total_seconds = speech_activity_seconds(
        audio,
        sample_rate=sample_rate,
        frame_seconds=frame_seconds,
        profile=profile,
    )
    if total_seconds <= 0:
        return 0.0
    return active_seconds / total_seconds


def has_sufficient_speech_activity(
    audio,
    *,
    sample_rate=16000,
    profile=DEFAULT_ASR_AUDIO_PROFILE,
):
    if is_silent_audio(audio):
        return False
    config = audio_quality_profile(profile)
    active_seconds, total_seconds = speech_activity_seconds(
        audio,
        sample_rate=sample_rate,
        profile=config,
    )
    if total_seconds <= 0:
        return False
    required_seconds = (
        config.min_short_chunk_speech_activity_seconds
        if total_seconds < 2.0
        else config.min_speech_activity_seconds
    )
    return (
        active_seconds >= required_seconds
        and active_seconds / total_seconds >= config.min_speech_activity_ratio
    )


def should_keep_text(text):
    clean = (text or "").strip()
    if not clean:
        return False
    return clean.upper() not in {"[SILENCE]", "[BLANK_AUDIO]"}


def transcript_word_count(text):
    return len(normalize_transcript_text(text).split())


def speech_activity_supports_transcript_text(
    text,
    audio,
    *,
    sample_rate=16000,
    profile=DEFAULT_ASR_AUDIO_PROFILE,
):
    words = transcript_word_count(text)
    if words <= 0:
        return False
    active_seconds, total_seconds = speech_activity_seconds(
        audio,
        sample_rate=sample_rate,
        profile=profile,
    )
    if total_seconds <= 0:
        return False
    if active_seconds <= 0:
        return False
    total_supported_words = total_seconds * MAX_TRANSCRIPT_WORDS_PER_TOTAL_SECOND
    if words > total_supported_words:
        return False
    active_supported_words = active_seconds * MAX_TRANSCRIPT_WORDS_PER_ACTIVE_SECOND
    config = audio_quality_profile(profile)
    if active_seconds <= max(1.0, config.min_short_chunk_speech_activity_seconds):
        return words <= active_supported_words
    if active_seconds < config.min_speech_activity_seconds:
        return words <= active_supported_words
    return True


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


def should_keep_result(
    result,
    text=None,
    audio=None,
    sample_rate=16000,
    allowed_languages=None,
    profile=DEFAULT_ASR_AUDIO_PROFILE,
):
    result = result or {}
    clean = (text if text is not None else result.get("text", "")).strip()
    if not should_keep_text(clean):
        return False
    if allowed_languages:
        language = _result_language_code(result)
        if language and language not in allowed_languages:
            return False
    if audio is not None:
        if not speech_activity_supports_transcript_text(
            clean,
            audio,
            sample_rate=sample_rate,
            profile=profile,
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
