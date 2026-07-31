"""Shared ASR audio and result filtering helpers."""

import re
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
    "REPEATED_TRANSCRIPT_TAIL_MAX_UNIT_WORDS",
    "REPEATED_TRANSCRIPT_TAIL_MIN_REPEATS",
    "REPEATED_TRANSCRIPT_TAIL_MIN_UNIT_CHARS",
    "SILENCE_PEAK_THRESHOLD",
    "SILENCE_RMS_THRESHOLD",
    "SPARSE_AUDIO_ACTIVITY_RATIO_THRESHOLD",
    "SPARSE_AUDIO_ACTIVITY_RMS_THRESHOLD",
    "SPEECH_ACTIVITY_BAND_FILTER_ORDER",
    "SPEECH_ACTIVITY_BAND_HIGH_HZ",
    "SPEECH_ACTIVITY_BAND_LOW_HZ",
    "SPEECH_ACTIVITY_FRAME_SECONDS",
    "SPEECH_ACTIVITY_TRIM_PADDING_SECONDS",
    "ASRAudioTrimResult",
    "ASRAudioQualityProfile",
    "RepeatedTranscriptTailTrimResult",
    "asr_audio_trim_metadata",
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
    "repeated_transcript_tail_trim_metadata",
    "trim_repeated_transcript_tail",
    "trim_to_speech_activity",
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
SPEECH_ACTIVITY_TRIM_PADDING_SECONDS = 0.35
MIN_SPEECH_ACTIVITY_SECONDS = 0.5
MIN_SHORT_CHUNK_SPEECH_ACTIVITY_SECONDS = 0.25
MIN_SPEECH_ACTIVITY_RATIO = 0.18
NO_SPEECH_REJECT_THRESHOLD = 0.75
REPEATED_TRANSCRIPT_TAIL_MIN_REPEATS = 3
REPEATED_TRANSCRIPT_TAIL_MAX_UNIT_WORDS = 8
REPEATED_TRANSCRIPT_TAIL_MIN_UNIT_CHARS = 8
_REPEATED_TRANSCRIPT_SENTENCE_RE = re.compile(
    r"\s*[^.!?\u2026]+(?:[.!?\u2026]+|$)",
    re.UNICODE,
)


@dataclass(frozen=True)
class ASRAudioQualityProfile:
    name: str
    min_speech_activity_seconds: float
    min_short_chunk_speech_activity_seconds: float
    min_speech_activity_ratio: float = MIN_SPEECH_ACTIVITY_RATIO
    use_speech_band: bool = True


@dataclass(frozen=True)
class ASRAudioTrimResult:
    audio: np.ndarray
    start_sample: int
    end_sample: int
    original_samples: int
    active_start_sample: int | None
    active_end_sample: int | None
    padding_seconds: float

    @property
    def trimmed(self):
        return self.start_sample > 0 or self.end_sample < self.original_samples


@dataclass(frozen=True)
class RepeatedTranscriptTailTrimResult:
    text: str
    trimmed: bool
    start: int | None = None
    end: int | None = None
    repeated_unit: str = ""
    repeat_count: int = 0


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


def _sample_rate_float(sample_rate):
    try:
        value = float(sample_rate)
    except (TypeError, ValueError):
        return 0.0
    if value <= 0.0:
        return 0.0
    return value


def _speech_activity_frame_ranges(
    audio,
    *,
    sample_rate=16000,
    frame_seconds=SPEECH_ACTIVITY_FRAME_SECONDS,
    profile=DEFAULT_ASR_AUDIO_PROFILE,
):
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    rate = _sample_rate_float(sample_rate)
    if arr.size == 0 or rate <= 0.0:
        return arr, rate, []
    activity_audio = _speech_activity_audio(
        arr,
        sample_rate=sample_rate,
        profile=profile,
    )
    frame_size = max(1, int(rate * frame_seconds))
    frames = []
    for start in range(0, activity_audio.size, frame_size):
        end = min(activity_audio.size, start + frame_size)
        frame = activity_audio[start:end]
        if frame.size == 0:
            continue
        frames.append(
            (
                start,
                end,
                audio_rms(frame) >= SPARSE_AUDIO_ACTIVITY_RMS_THRESHOLD,
            )
        )
    return arr, rate, frames


def speech_activity_seconds(
    audio,
    *,
    sample_rate=16000,
    frame_seconds=SPEECH_ACTIVITY_FRAME_SECONDS,
    profile=DEFAULT_ASR_AUDIO_PROFILE,
):
    arr, rate, frames = _speech_activity_frame_ranges(
        audio,
        sample_rate=sample_rate,
        frame_seconds=frame_seconds,
        profile=profile,
    )
    if arr.size == 0 or rate <= 0.0:
        return 0.0, 0.0
    total_seconds = arr.size / rate
    active_seconds = 0.0
    for start, end, active in frames:
        if active:
            active_seconds += (end - start) / rate
    return active_seconds, total_seconds


def trim_to_speech_activity(
    audio,
    *,
    sample_rate=16000,
    frame_seconds=SPEECH_ACTIVITY_FRAME_SECONDS,
    padding_seconds=SPEECH_ACTIVITY_TRIM_PADDING_SECONDS,
    profile=DEFAULT_ASR_AUDIO_PROFILE,
):
    arr, rate, frames = _speech_activity_frame_ranges(
        audio,
        sample_rate=sample_rate,
        frame_seconds=frame_seconds,
        profile=profile,
    )
    if arr.size == 0 or rate <= 0.0:
        return ASRAudioTrimResult(
            audio=arr.astype(np.float32, copy=True),
            start_sample=0,
            end_sample=arr.size,
            original_samples=arr.size,
            active_start_sample=None,
            active_end_sample=None,
            padding_seconds=float(padding_seconds),
        )
    active_frames = [(start, end) for start, end, active in frames if active]
    if not active_frames:
        return ASRAudioTrimResult(
            audio=arr.astype(np.float32, copy=True),
            start_sample=0,
            end_sample=arr.size,
            original_samples=arr.size,
            active_start_sample=None,
            active_end_sample=None,
            padding_seconds=float(padding_seconds),
        )
    active_start = active_frames[0][0]
    active_end = active_frames[-1][1]
    padding_samples = max(0, int(rate * float(padding_seconds)))
    start_sample = max(0, active_start - padding_samples)
    end_sample = min(arr.size, active_end + padding_samples)
    return ASRAudioTrimResult(
        audio=arr[start_sample:end_sample].astype(np.float32, copy=True),
        start_sample=start_sample,
        end_sample=end_sample,
        original_samples=arr.size,
        active_start_sample=active_start,
        active_end_sample=active_end,
        padding_seconds=float(padding_seconds),
    )


def asr_audio_trim_metadata(result, *, sample_rate=16000):
    rate = _sample_rate_float(sample_rate)
    original_samples = int(getattr(result, "original_samples", 0) or 0)
    start_sample = int(getattr(result, "start_sample", 0) or 0)
    end_sample = int(getattr(result, "end_sample", start_sample) or start_sample)
    active_start_sample = getattr(result, "active_start_sample", None)
    active_end_sample = getattr(result, "active_end_sample", None)

    def seconds(value):
        if value is None or rate <= 0.0:
            return None
        return float(value) / rate

    return {
        "trimmed": bool(getattr(result, "trimmed", False)),
        "start_sample": start_sample,
        "end_sample": end_sample,
        "original_samples": original_samples,
        "trimmed_samples": max(0, end_sample - start_sample),
        "start_seconds": seconds(start_sample),
        "end_seconds": seconds(end_sample),
        "original_duration_seconds": seconds(original_samples),
        "trimmed_duration_seconds": seconds(max(0, end_sample - start_sample)),
        "active_start_seconds": seconds(active_start_sample),
        "active_end_seconds": seconds(active_end_sample),
        "padding_seconds": float(getattr(result, "padding_seconds", 0.0) or 0.0),
    }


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


def _normalized_tail_unit(value):
    normalized = normalize_transcript_text(value)
    words = normalized.split()
    compact_chars = len(normalized.replace(" ", ""))
    if len(words) > REPEATED_TRANSCRIPT_TAIL_MAX_UNIT_WORDS:
        return "", words, compact_chars
    if len(words) < 2 and compact_chars < REPEATED_TRANSCRIPT_TAIL_MIN_UNIT_CHARS:
        return "", words, compact_chars
    return normalized, words, compact_chars


def _sentence_units(text):
    units = []
    for match in _REPEATED_TRANSCRIPT_SENTENCE_RE.finditer(text or ""):
        raw = match.group(0)
        normalized, words, _compact_chars = _normalized_tail_unit(raw)
        if normalized:
            units.append(
                {
                    "start": match.start(),
                    "end": match.end(),
                    "raw": raw,
                    "normalized": normalized,
                    "words": words,
                }
            )
    return units


def _trim_repeated_sentence_tail(text, *, min_repeats):
    units = _sentence_units(text)
    if not units:
        return None
    last = units[-1]
    count = 1
    index = len(units) - 2
    while index >= 0 and units[index]["normalized"] == last["normalized"]:
        count += 1
        index -= 1
    if count < min_repeats:
        return None
    start = units[index + 1]["start"]
    return RepeatedTranscriptTailTrimResult(
        text=text[:start].rstrip(),
        trimmed=True,
        start=start,
        end=len(text),
        repeated_unit=last["raw"].strip(),
        repeat_count=count,
    )


def _word_units(text):
    units = []
    for match in re.finditer(r"\w+", text or "", re.UNICODE):
        normalized = normalize_transcript_text(match.group(0))
        if normalized:
            units.append(
                {
                    "start": match.start(),
                    "end": match.end(),
                    "normalized": normalized,
                }
            )
    return units


def _trim_repeated_word_tail(text, *, min_repeats, max_unit_words):
    words = _word_units(text)
    if len(words) < min_repeats * 2:
        return None
    max_words = min(max_unit_words, len(words) // min_repeats)
    for unit_words in range(max_words, 1, -1):
        tail = [word["normalized"] for word in words[-unit_words:]]
        normalized = " ".join(tail)
        normalized, _words, _compact_chars = _normalized_tail_unit(normalized)
        if not normalized:
            continue
        count = 1
        before = len(words) - unit_words
        while before - unit_words >= 0:
            candidate = [
                word["normalized"]
                for word in words[before - unit_words:before]
            ]
            if candidate != tail:
                break
            count += 1
            before -= unit_words
        if count < min_repeats:
            continue
        start = words[len(words) - count * unit_words]["start"]
        return RepeatedTranscriptTailTrimResult(
            text=text[:start].rstrip(" \t\r\n,;:-"),
            trimmed=True,
            start=start,
            end=len(text),
            repeated_unit=text[words[-unit_words]["start"]:words[-1]["end"]].strip(),
            repeat_count=count,
        )
    return None


def trim_repeated_transcript_tail(
    text,
    *,
    min_repeats=REPEATED_TRANSCRIPT_TAIL_MIN_REPEATS,
    max_unit_words=REPEATED_TRANSCRIPT_TAIL_MAX_UNIT_WORDS,
):
    value = str(text or "")
    if not value.strip():
        return RepeatedTranscriptTailTrimResult(value, False)
    min_repeats = max(2, int(min_repeats))
    max_unit_words = max(2, int(max_unit_words))
    result = _trim_repeated_sentence_tail(value, min_repeats=min_repeats)
    if result is not None:
        return result
    result = _trim_repeated_word_tail(
        value,
        min_repeats=min_repeats,
        max_unit_words=max_unit_words,
    )
    if result is not None:
        return result
    return RepeatedTranscriptTailTrimResult(value, False)


def repeated_transcript_tail_trim_metadata(result):
    return {
        "trimmed": bool(getattr(result, "trimmed", False)),
        "start": getattr(result, "start", None),
        "end": getattr(result, "end", None),
        "repeated_unit": str(getattr(result, "repeated_unit", "") or ""),
        "repeat_count": int(getattr(result, "repeat_count", 0) or 0),
    }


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
