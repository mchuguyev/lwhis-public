"""Shared ASR audio and result filtering helpers."""

import re
import zlib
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
    "MAX_ASR_COMPRESSION_RATIO",
    "MAX_ASR_SEGMENT_END_OVERRUN_SECONDS",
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
    "ASRAudioPreparationResult",
    "RepeatedTranscriptTailTrimResult",
    "TrailingTranscriptSegmentTrimResult",
    "asr_audio_preparation_metadata",
    "asr_audio_trim_metadata",
    "audio_quality_profile",
    "audio_peak",
    "audio_rms",
    "has_sufficient_speech_activity",
    "has_pathological_compression",
    "has_pathological_repetition",
    "is_low_confidence_audio",
    "is_silent_audio",
    "is_standalone_subtitle_artifact",
    "normalize_transcript_text",
    "prepare_audio_for_asr",
    "should_keep_result",
    "should_keep_text",
    "speech_activity_ratio",
    "speech_activity_seconds",
    "speech_activity_supports_transcript_text",
    "trailing_transcript_segment_trim_metadata",
    "result_after_segment_trim",
    "filter_unsupported_transcript_segments",
    "repeated_transcript_tail_trim_metadata",
    "trim_trailing_unsupported_segment",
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
MAX_ASR_COMPRESSION_RATIO = 3.0
MAX_ASR_SEGMENT_END_OVERRUN_SECONDS = 1.0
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
class ASRAudioPreparationResult:
    audio: np.ndarray
    should_transcribe: bool
    reason: str
    trim: ASRAudioTrimResult
    active_seconds: float
    total_seconds: float
    speech_activity_ratio: float
    rms: float
    peak: float

    @property
    def trimmed(self):
        return self.trim.trimmed


@dataclass(frozen=True)
class RepeatedTranscriptTailTrimResult:
    text: str
    trimmed: bool
    start: int | None = None
    end: int | None = None
    repeated_unit: str = ""
    repeat_count: int = 0


@dataclass(frozen=True)
class TrailingTranscriptSegmentTrimResult:
    text: str
    trimmed: bool
    start: int | None = None
    end: int | None = None
    segment_text: str = ""
    reason: str = ""
    removed_segment_indices: tuple[int, ...] = ()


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


def audio_peak(audio):
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0
    return float(np.max(np.abs(arr)))


def is_silent_audio(audio):
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return True
    return audio_rms(arr) < SILENCE_RMS_THRESHOLD and audio_peak(arr) < SILENCE_PEAK_THRESHOLD


def is_low_confidence_audio(audio):
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return True
    return (
        audio_rms(arr) < LOW_CONFIDENCE_AUDIO_RMS_THRESHOLD
        and audio_peak(arr) < LOW_CONFIDENCE_AUDIO_PEAK_THRESHOLD
    )


def normalize_transcript_text(text):
    clean = " ".join((text or "").lower().strip().split())
    return clean.strip(".,!?\u2026:; ")


def is_standalone_subtitle_artifact(text):
    """Deprecated compatibility API: text alone cannot establish hallucination."""
    return False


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


def _speech_activity_metrics_from_frames(arr, rate, frames):
    if arr.size == 0 or rate <= 0.0:
        return 0.0, 0.0, 0.0
    total_seconds = arr.size / rate
    active_seconds = 0.0
    for start, end, active in frames:
        if active:
            active_seconds += (end - start) / rate
    ratio = active_seconds / total_seconds if total_seconds > 0.0 else 0.0
    return active_seconds, total_seconds, ratio


def _speech_activity_metrics_for_range(arr, rate, frames, start_sample, end_sample):
    start_sample = max(0, int(start_sample))
    end_sample = min(int(getattr(arr, "size", 0) or 0), int(end_sample))
    if arr.size == 0 or rate <= 0.0 or end_sample <= start_sample:
        return 0.0, 0.0, 0.0
    total_seconds = (end_sample - start_sample) / rate
    active_seconds = 0.0
    for frame_start, frame_end, active in frames:
        if not active:
            continue
        overlap_start = max(start_sample, frame_start)
        overlap_end = min(end_sample, frame_end)
        if overlap_end > overlap_start:
            active_seconds += (overlap_end - overlap_start) / rate
    ratio = active_seconds / total_seconds if total_seconds > 0.0 else 0.0
    return active_seconds, total_seconds, ratio


def _has_sufficient_speech_activity_metrics(
    *,
    active_seconds,
    total_seconds,
    ratio,
    rms,
    peak,
    profile,
):
    if rms < SILENCE_RMS_THRESHOLD and peak < SILENCE_PEAK_THRESHOLD:
        return False
    if total_seconds <= 0:
        return False
    config = audio_quality_profile(profile)
    required_seconds = (
        config.min_short_chunk_speech_activity_seconds
        if total_seconds < 2.0
        else config.min_speech_activity_seconds
    )
    return active_seconds >= required_seconds and ratio >= config.min_speech_activity_ratio


def _speech_activity_trim_from_frames(
    arr,
    rate,
    frames,
    *,
    padding_seconds=SPEECH_ACTIVITY_TRIM_PADDING_SECONDS,
):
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
    return _speech_activity_trim_from_frames(
        arr,
        rate,
        frames,
        padding_seconds=padding_seconds,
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


def _untrimmed_audio_result(audio):
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    return ASRAudioTrimResult(
        audio=arr.astype(np.float32, copy=True),
        start_sample=0,
        end_sample=arr.size,
        original_samples=arr.size,
        active_start_sample=None,
        active_end_sample=None,
        padding_seconds=0.0,
    )


def prepare_audio_for_asr(
    audio,
    *,
    sample_rate=16000,
    profile=DEFAULT_ASR_AUDIO_PROFILE,
    trim=True,
):
    config = audio_quality_profile(profile)
    arr, rate, frames = _speech_activity_frame_ranges(
        audio,
        sample_rate=sample_rate,
        profile=config,
    )
    if trim:
        trim_result = _speech_activity_trim_from_frames(
            arr,
            rate,
            frames,
        )
    else:
        trim_result = ASRAudioTrimResult(
            audio=arr.astype(np.float32, copy=True),
            start_sample=0,
            end_sample=arr.size,
            original_samples=arr.size,
            active_start_sample=None,
            active_end_sample=None,
            padding_seconds=0.0,
        )
    prepared_audio = trim_result.audio
    active_seconds, total_seconds, ratio = _speech_activity_metrics_for_range(
        arr,
        rate,
        frames,
        trim_result.start_sample,
        trim_result.end_sample,
    )
    rms = audio_rms(prepared_audio)
    peak = audio_peak(prepared_audio)
    should_transcribe = _has_sufficient_speech_activity_metrics(
        active_seconds=active_seconds,
        total_seconds=total_seconds,
        ratio=ratio,
        rms=rms,
        peak=peak,
        profile=config,
    )
    reason = ""
    if not should_transcribe:
        reason = (
            "silent audio"
            if rms < SILENCE_RMS_THRESHOLD and peak < SILENCE_PEAK_THRESHOLD
            else "insufficient speech activity"
        )
    return ASRAudioPreparationResult(
        audio=prepared_audio,
        should_transcribe=should_transcribe,
        reason=reason,
        trim=trim_result,
        active_seconds=active_seconds,
        total_seconds=total_seconds,
        speech_activity_ratio=ratio,
        rms=rms,
        peak=peak,
    )


def asr_audio_preparation_metadata(result, *, sample_rate=16000):
    return {
        "should_transcribe": bool(getattr(result, "should_transcribe", False)),
        "reason": str(getattr(result, "reason", "") or ""),
        "trimmed": bool(getattr(result, "trimmed", False)),
        "duration_seconds": float(getattr(result, "total_seconds", 0.0) or 0.0),
        "speech_activity_seconds": float(getattr(result, "active_seconds", 0.0) or 0.0),
        "speech_activity_ratio": float(getattr(result, "speech_activity_ratio", 0.0) or 0.0),
        "audio_rms": float(getattr(result, "rms", 0.0) or 0.0),
        "audio_peak": float(getattr(result, "peak", 0.0) or 0.0),
        "trim": asr_audio_trim_metadata(getattr(result, "trim", None), sample_rate=sample_rate),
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
        # Ineligible sentences still separate runs and define the real text tail.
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
    if not last["normalized"]:
        return None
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
    audio_preparation=None,
):
    words = transcript_word_count(text)
    if words <= 0:
        return False
    if audio_preparation is not None and audio is audio_preparation.audio:
        # Reuse the original frame grid; trimming must not change word support.
        if not audio_preparation.should_transcribe:
            return False
        active_seconds = audio_preparation.active_seconds
        total_seconds = audio_preparation.total_seconds
    else:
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


def _audio_duration_seconds(audio, sample_rate):
    if audio is None:
        return None
    try:
        samples = len(np.asarray(audio, dtype=np.float32).reshape(-1))
        rate = float(sample_rate or 0)
    except (TypeError, ValueError):
        return None
    if samples <= 0 or rate <= 0:
        return 0.0
    return samples / rate


def _segment_exceeds_audio_duration(segment, audio_duration_seconds):
    if audio_duration_seconds is None:
        return False
    end = _safe_float((segment or {}).get("end"))
    if end is None:
        return False
    return end > float(audio_duration_seconds) + MAX_ASR_SEGMENT_END_OVERRUN_SECONDS


def _text_without_trailing_segment(text, segment_text):
    value = str(text or "")
    segment_text = str(segment_text or "").strip()
    if not value.strip() or not segment_text:
        return None, None, None
    trimmed_end = len(value.rstrip())
    candidate = value[:trimmed_end]
    start = candidate.rfind(segment_text)
    if start < 0:
        return None, None, None
    suffix = candidate[start + len(segment_text):]
    if suffix.strip():
        return None, None, None
    clean = candidate[:start].rstrip()
    return clean, start, trimmed_end


def _segment_speech_activity_status(
    segment,
    audio,
    *,
    sample_rate=16000,
    profile=DEFAULT_ASR_AUDIO_PROFILE,
):
    if audio is None:
        return None
    start = _safe_float((segment or {}).get("start"))
    end = _safe_float((segment or {}).get("end"))
    if start is None or end is None or not np.isfinite(start) or not np.isfinite(end) or end < start or start < 0:
        return None
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    rate = _sample_rate_float(sample_rate)
    if rate <= 0.0:
        return None
    if arr.size == 0:
        return "unsupported"
    if end == start:
        # Collapsed timestamps are only rejected when their neighborhood is silent.
        start, end = max(0.0, start - 0.12), end + 0.12
    start_sample = max(0, int(start * rate))
    end_sample = min(arr.size, int(end * rate))
    if end_sample <= start_sample:
        return "unsupported"
    chunk = arr[start_sample:end_sample]
    active_seconds, total_seconds = speech_activity_seconds(
        chunk,
        sample_rate=sample_rate,
        profile=profile,
    )
    ratio = active_seconds / total_seconds if total_seconds > 0.0 else 0.0
    if active_seconds <= 0.0:
        return "unsupported"
    if _has_sufficient_speech_activity_metrics(
        active_seconds=active_seconds,
        total_seconds=total_seconds,
        ratio=ratio,
        rms=audio_rms(chunk),
        peak=audio_peak(chunk),
        profile=profile,
    ):
        return "supported"
    return "weak"


def _segment_has_reliable_timing(segments, index, audio_duration):
    segment = segments[index] or {}
    start = _safe_float(segment.get("start"))
    end = _safe_float(segment.get("end"))
    if (start is None or end is None or not np.isfinite(start) or not np.isfinite(end)
            or start < 0.0 or end <= start or audio_duration is None
            or not np.isfinite(audio_duration) or end > audio_duration):
        return False
    # Density cannot establish a hallucination when the alignment contradicts
    # neighboring segments or its own word timestamps.
    for neighbor_index, is_previous in ((index - 1, True), (index + 1, False)):
        if not 0 <= neighbor_index < len(segments):
            continue
        neighbor = segments[neighbor_index] or {}
        neighbor_start = _safe_float(neighbor.get("start"))
        neighbor_end = _safe_float(neighbor.get("end"))
        if (neighbor_start is None or neighbor_end is None
                or not np.isfinite(neighbor_start) or not np.isfinite(neighbor_end)
                or neighbor_start < 0.0 or neighbor_end < neighbor_start):
            return False
        if is_previous and neighbor_end > start + 1e-6:
            return False
        if not is_previous and end > neighbor_start + 1e-6:
            return False
    previous_end = start
    for word in segment.get("words") or ():
        word_start = _safe_float(word.get("start"))
        word_end = _safe_float(word.get("end"))
        if (word_start is None or word_end is None
                or not np.isfinite(word_start) or not np.isfinite(word_end)
                or word_end <= word_start or word_start < previous_end - 1e-6
                or word_end > end + 1e-6):
            return False
        previous_end = word_end
    return True


def _segment_has_excessive_density(segments, index, audio_duration):
    segment = segments[index] or {}
    start = _safe_float(segment.get("start"))
    end = _safe_float(segment.get("end"))
    if start is None or end is None or end <= start:
        return False
    words = transcript_word_count(str(segment.get("text") or ""))
    # A short word can legitimately have a very narrow alignment interval.
    if words < 2 or words <= (end - start) * MAX_TRANSCRIPT_WORDS_PER_TOTAL_SECOND + 1e-6:
        return False
    return _segment_has_reliable_timing(segments, index, audio_duration)


def trim_trailing_unsupported_segment(
    result,
    *,
    text=None,
    audio=None,
    sample_rate=16000,
    profile=DEFAULT_ASR_AUDIO_PROFILE,
):
    result = result or {}
    value = str(text if text is not None else result.get("text", "") or "")
    segments = result.get("segments") or []
    text_segments = [
        (index, segment)
        for index, segment in enumerate(segments)
        if str((segment or {}).get("text", "")).strip()
    ]
    if not value.strip() or not text_segments:
        return TrailingTranscriptSegmentTrimResult(value, False)
    clean = value
    removed = []
    removed_text = []
    start = None
    for trailing_index, trailing in reversed(text_segments):
        segment_text = str(trailing.get("text", "") or "").strip()
        candidate, candidate_start, _ = _text_without_trailing_segment(clean, segment_text)
        if candidate is None:
            break
        speech_status = _segment_speech_activity_status(
            trailing, audio, sample_rate=sample_rate, profile=profile,
        )
        if speech_status != "unsupported":
            break
        clean, start = candidate, candidate_start
        removed.append(trailing_index)
        removed_text.append(segment_text)
    if not removed:
        return TrailingTranscriptSegmentTrimResult(value, False)
    return TrailingTranscriptSegmentTrimResult(
        text=clean,
        trimmed=True,
        start=start,
        end=len(value.rstrip()),
        segment_text=" ".join(reversed(removed_text)),
        reason="unsupported_trailing_segment",
        removed_segment_indices=tuple(reversed(removed)),
    )


def trailing_transcript_segment_trim_metadata(result):
    return {
        "trimmed": bool(getattr(result, "trimmed", False)),
        "start": getattr(result, "start", None),
        "end": getattr(result, "end", None),
        "segment_text": str(getattr(result, "segment_text", "") or ""),
        "reason": str(getattr(result, "reason", "") or ""),
        "removed_segment_indices": list(getattr(result, "removed_segment_indices", ())),
    }


def result_after_segment_trim(result, trim_metadata, *, text=None):
    """Keep the result text and retained segment metadata in agreement."""
    clean = dict(result or {})
    if text is not None:
        clean["text"] = text
    metadata = trim_metadata or {}
    if metadata.get("trimmed"):
        removed = set(metadata.get("removed_segment_indices") or ())
        clean["segments"] = [segment for index, segment in enumerate(clean.get("segments") or [])
                             if index not in removed]
    return clean


def filter_unsupported_transcript_segments(
    result, *, audio=None, sample_rate=16000, profile=DEFAULT_ASR_AUDIO_PROFILE,
    density_only=False,
):
    """Remove silent or weak, overly dense segments with unambiguous text mapping.

    Density-only callers also inspect confirmed compression suspects, but avoid
    extra audio scans for ordinary segments. The input metadata stays intact.
    """
    result = result or {}
    if audio is None:
        return result
    segments = result.get("segments") or []
    audio_duration = _audio_duration_seconds(audio, sample_rate)
    removed = set()
    density_removed = []
    compression_removed = []
    compression_suspects = _pathological_compression_indices(segments)
    for index, segment in enumerate(segments):
        if not str((segment or {}).get("text", "")).strip():
            continue
        dense = _segment_has_excessive_density(segments, index, audio_duration)
        compressed = index in compression_suspects
        if density_only and not dense and not compressed:
            continue
        status = _segment_speech_activity_status(
            segment, audio, sample_rate=sample_rate, profile=profile,
        )
        if dense and status in {"weak", "unsupported"}:
            removed.add(index)
            density_removed.append(index)
        elif compressed and status == "unsupported" and _segment_has_reliable_timing(
            segments, index, audio_duration,
        ):
            removed.add(index)
            compression_removed.append(index)
        elif not density_only and status == "unsupported":
            removed.add(index)
    if not removed:
        return result
    value = str(result.get("text") or "")
    spans = []
    cursor = 0
    for index, segment in enumerate(segments):
        text = str((segment or {}).get("text", "")).strip()
        if not text:
            continue
        start = value.find(text, cursor)
        if start < 0 or value[cursor:start].strip():
            # Preserve an unaligned aggregate transcript rather than lose unmapped text.
            return result
        spans.append((index, start, start + len(text)))
        cursor = start + len(text)
    if value[cursor:].strip():
        return result
    for index, start, end in reversed(spans):
        if index in removed:
            value = value[:start] + value[end:]
    clean = result_after_segment_trim(
        result, {"trimmed": True, "removed_segment_indices": removed},
        text=re.sub(r"\s{2,}", " ", value).strip(),
    )
    clean["_segment_cleanup"] = {
        "trimmed": True,
        "removed_segment_indices": sorted(removed),
        "density_removed_segment_indices": density_removed,
        "compression_removed_segment_indices": compression_removed,
        "reason": (
            "unsupported_compressed_segment" if compression_removed and not density_removed
            else "excessive_segment_density" if density_only else "unsupported_audio"
        ),
    }
    return clean


def _pathological_compression_indices(segments):
    suspects = {
        index for index, segment in enumerate(segments)
        if (_safe_float((segment or {}).get("compression_ratio")) or 0.0)
        >= MAX_ASR_COMPRESSION_RATIO
    }
    if not suspects:
        return set()
    # Whisper copies a decoder-window score onto every segment, before word
    # alignment can discard text. Recheck the retained window, not each small
    # segment: repetition can span several otherwise innocent fragments.
    groups = []
    for index, segment in enumerate(segments):
        seek = _safe_float((segment or {}).get("seek"))
        if seek is None or not np.isfinite(seek) or seek < 0:
            # Without a window identity, preserve the existing conservative gate.
            groups.append((None, [index]))
        elif groups and groups[-1][0] == seek:
            groups[-1][1].append(index)
        else:
            groups.append((seek, [index]))
    rejected = set()
    for seek, indices in groups:
        if not suspects.intersection(indices):
            continue
        if seek is None:
            rejected.update(suspects.intersection(indices))
            continue
        text = " ".join(str((segments[index] or {}).get("text") or "").strip()
                        for index in indices).strip()
        encoded = text.encode("utf-8")
        if encoded and len(encoded) / len(zlib.compress(encoded)) >= MAX_ASR_COMPRESSION_RATIO:
            rejected.update(indices)
    return rejected


def has_pathological_compression(segments):
    return bool(_pathological_compression_indices(segments))


def has_pathological_repetition(result, *, text=None):
    result = result or {}
    return has_pathological_compression(result.get("segments") or []) or _has_pathological_repeated_tail(
        str(text if text is not None else result.get("text") or ""),
    )


def _has_pathological_repeated_tail(text):
    trim = trim_repeated_transcript_tail(text)
    if not trim.trimmed:
        return False
    original_words = transcript_word_count(text)
    kept_words = transcript_word_count(trim.text)
    removed_words = max(0, original_words - kept_words)
    return (
        int(getattr(trim, "repeat_count", 0) or 0) >= REPEATED_TRANSCRIPT_TAIL_MIN_REPEATS
        and original_words >= 10
        and removed_words >= max(8, original_words // 2)
    )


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
    audio_preparation=None,
):
    result = result or {}
    clean = (text if text is not None else result.get("text", "")).strip()
    if not should_keep_text(clean):
        return False
    if allowed_languages:
        language = _result_language_code(result)
        if language and language not in allowed_languages:
            return False
    segments = result.get("segments") or []
    text_segments = [
        segment
        for segment in segments
        if str(segment.get("text", "")).strip()
    ]
    if text_segments:
        if has_pathological_compression(text_segments):
            return False
        audio_duration = _audio_duration_seconds(audio, sample_rate)
        if any(_segment_exceeds_audio_duration(segment, audio_duration) for segment in text_segments):
            return False
    if _has_pathological_repeated_tail(clean):
        return False
    if audio is not None:
        if not speech_activity_supports_transcript_text(
            clean,
            audio,
            sample_rate=sample_rate,
            profile=profile,
            audio_preparation=audio_preparation,
        ):
            return False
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
