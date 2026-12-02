"""Single source of truth for ordinary dictation transcription quality."""

from dataclasses import dataclass
import math

from asr import ASR_PRIORITY_HIGH, TranscribeRequest
from asr_result_filter import (
    ASR_AUDIO_PROFILE_DICTATION,
    has_sufficient_speech_activity,
    should_keep_result as should_keep_asr_result,
    result_after_segment_trim,
)
from asr_audio_filter import has_pathological_repetition, prepare_audio_for_asr, trim_to_speech_activity
from dictation_language import DICTATION_LANGUAGE_ENGLISH, dictation_asr_language
from live_decode import (
    LIVE_DECODE_BEAM_3,
    LIVE_DECODE_GREEDY,
    decode_diagnostics_label,
    transcribe_decode_kwargs,
)


DICTATION_DEFAULT_MODEL_KEY = "turbo"
DICTATION_MODEL_KEY = DICTATION_DEFAULT_MODEL_KEY
DICTATION_MODEL_CHOICES = ("turbo", "large-v3")
DICTATION_MODEL_LABELS = {
    "turbo": "Turbo",
    "large-v3": "Large V3",
}
DICTATION_DECODE_MODE = LIVE_DECODE_BEAM_3
DICTATION_WORD_TIMESTAMPS = True
DICTATION_TRANSCRIBE_PROFILE_QUALITY = "quality"
DICTATION_TRANSCRIBE_PROFILE_SHORT_FAST = "short_fast"
DICTATION_SHORT_FAST_AUDIO_SECONDS = 3.0
DICTATION_SHORT_FAST_QUALITY_FALLBACK_MIN_AUDIO_SECONDS = 0.25
DICTATION_EMPTY_QUALITY_RECOVERY_MIN_AUDIO_SECONDS = 5.0
DICTATION_EMPTY_QUALITY_RECOVERY_MIN_ACTIVE_SECONDS = 1.0
DICTATION_EMPTY_QUALITY_RECOVERY_NO_SPEECH_THRESHOLD = 0.90
DICTATION_REPETITION_RECOVERY_MIN_AUDIO_SECONDS = 5.0
DICTATION_REPETITION_RECOVERY_MIN_ACTIVE_SECONDS = 1.0


@dataclass(frozen=True)
class DictationResultKeepDecision:
    keep: bool
    salvage_reason: str = ""


def normalize_dictation_model_key(value):
    key = str(value or "").strip()
    if key in DICTATION_MODEL_CHOICES:
        return key
    return DICTATION_DEFAULT_MODEL_KEY


def dictation_model_label(model_key):
    return DICTATION_MODEL_LABELS[normalize_dictation_model_key(model_key)]


def normalize_dictation_transcribe_profile(value):
    if value == DICTATION_TRANSCRIBE_PROFILE_SHORT_FAST:
        return DICTATION_TRANSCRIBE_PROFILE_SHORT_FAST
    return DICTATION_TRANSCRIBE_PROFILE_QUALITY


def dictation_transcribe_profile(audio_duration_seconds=None):
    try:
        duration = float(audio_duration_seconds)
    except (TypeError, ValueError):
        return DICTATION_TRANSCRIBE_PROFILE_QUALITY
    if 0.0 <= duration < DICTATION_SHORT_FAST_AUDIO_SECONDS:
        return DICTATION_TRANSCRIBE_PROFILE_SHORT_FAST
    return DICTATION_TRANSCRIBE_PROFILE_QUALITY


def _resolved_transcribe_profile(profile=None, audio_duration_seconds=None):
    if profile is not None:
        return normalize_dictation_transcribe_profile(profile)
    return dictation_transcribe_profile(audio_duration_seconds)


def dictation_transcribe_profile_is_fast(profile):
    return (
        normalize_dictation_transcribe_profile(profile)
        == DICTATION_TRANSCRIBE_PROFILE_SHORT_FAST
    )


def should_run_short_fast_quality_fallback(profile, audio_duration_seconds):
    if not dictation_transcribe_profile_is_fast(profile):
        return False
    try:
        duration = float(audio_duration_seconds)
    except (TypeError, ValueError):
        return False
    # The caller has already gated acoustic speech activity. A subsecond reply
    # needs recovery just as much as a longer phrase after a rejected fast pass.
    return math.isfinite(duration) and duration >= DICTATION_SHORT_FAST_QUALITY_FALLBACK_MIN_AUDIO_SECONDS


def should_run_empty_quality_recovery(profile, result, *, audio_duration_seconds, active_seconds):
    if normalize_dictation_transcribe_profile(profile) != DICTATION_TRANSCRIBE_PROFILE_QUALITY:
        return False
    if str((result or {}).get("text") or "").strip() or (result or {}).get("segments"):
        return False
    try:
        duration = float(audio_duration_seconds)
        activity = float(active_seconds)
    except (TypeError, ValueError):
        return False
    return (
        math.isfinite(duration)
        and math.isfinite(activity)
        and duration >= DICTATION_EMPTY_QUALITY_RECOVERY_MIN_AUDIO_SECONDS
        and activity >= DICTATION_EMPTY_QUALITY_RECOVERY_MIN_ACTIVE_SECONDS
    )


def dictation_empty_quality_recovery_options(options):
    recovered = dict(options)
    recovered.update({
        "condition_on_previous_text": False,
        "no_speech_threshold": DICTATION_EMPTY_QUALITY_RECOVERY_NO_SPEECH_THRESHOLD,
        "word_timestamps": False,
    })
    recovered.pop("hallucination_silence_threshold", None)
    return recovered


def should_run_repetition_quality_recovery(
    profile, result, *, text, transcript_cleanup, audio_duration_seconds, active_seconds,
):
    """One retry for rejected, nonempty long speech, never for accepted text."""
    if normalize_dictation_transcribe_profile(profile) != DICTATION_TRANSCRIBE_PROFILE_QUALITY:
        return False
    if not str(text or "").strip():
        return False
    try:
        duration, activity = float(audio_duration_seconds), float(active_seconds)
    except (TypeError, ValueError):
        return False
    if not (
        math.isfinite(duration) and math.isfinite(activity)
        and duration >= DICTATION_REPETITION_RECOVERY_MIN_AUDIO_SECONDS
        and activity >= DICTATION_REPETITION_RECOVERY_MIN_ACTIVE_SECONDS
    ):
        return False
    retained = result_after_segment_trim(
        result, (transcript_cleanup or {}).get("trailing_segment"), text=text,
    )
    retained = result_after_segment_trim(
        retained, (transcript_cleanup or {}).get("segment_filter"), text=text,
    )
    return has_pathological_repetition(retained, text=text)


def dictation_repetition_recovery_options(options):
    # Keep alignment and acoustic safeguards; only remove decoder text history.
    return {**options, "condition_on_previous_text": False}


def dictation_result_keep_decision(
    result,
    *,
    text=None,
    audio=None,
    sample_rate=16000,
    allowed_languages=None,
    transcript_cleanup=None,
    audio_preparation=None,
):
    result = result_after_segment_trim(
        result, (transcript_cleanup or {}).get("trailing_segment"), text=text,
    )
    result = result_after_segment_trim(
        result, (transcript_cleanup or {}).get("segment_filter"), text=text,
    )
    if should_keep_asr_result(
        result,
        text=text,
        audio=audio,
        sample_rate=sample_rate,
        allowed_languages=allowed_languages,
        profile=ASR_AUDIO_PROFILE_DICTATION,
        audio_preparation=audio_preparation,
    ):
        return DictationResultKeepDecision(True)

    clean = (text if text is not None else (result or {}).get("text", "")).strip()
    if not clean or not (transcript_cleanup or {}).get("trimmed"):
        return DictationResultKeepDecision(False)

    sanitized_result = dict(result or {})
    sanitized_result["text"] = clean
    sanitized_result["segments"] = []
    if should_keep_asr_result(
        sanitized_result,
        text=clean,
        audio=audio,
        sample_rate=sample_rate,
        allowed_languages=allowed_languages,
        profile=ASR_AUDIO_PROFILE_DICTATION,
        audio_preparation=audio_preparation,
    ):
        return DictationResultKeepDecision(True, salvage_reason="trimmed_repeated_tail")

    return DictationResultKeepDecision(False)


def dictation_decode_mode(profile=DICTATION_TRANSCRIBE_PROFILE_QUALITY):
    if dictation_transcribe_profile_is_fast(profile):
        return LIVE_DECODE_GREEDY
    return DICTATION_DECODE_MODE


def dictation_transcribe_options(profile=DICTATION_TRANSCRIBE_PROFILE_QUALITY):
    fast_profile = dictation_transcribe_profile_is_fast(profile)
    word_timestamps = False if fast_profile else DICTATION_WORD_TIMESTAMPS
    options = {
        "temperature": 0.0,
        "condition_on_previous_text": not fast_profile,
        "no_speech_threshold": 0.65,
        "word_timestamps": word_timestamps,
    }
    if word_timestamps:
        options["hallucination_silence_threshold"] = 1.0
    return options


def should_transcribe_dictation_audio(audio, *, sample_rate):
    return has_sufficient_speech_activity(
        audio,
        sample_rate=sample_rate,
        profile=ASR_AUDIO_PROFILE_DICTATION,
    )


def prepare_dictation_audio_for_asr(audio, *, sample_rate):
    return prepare_audio_for_asr(
        audio,
        sample_rate=sample_rate,
        profile=ASR_AUDIO_PROFILE_DICTATION,
    )


def trim_dictation_audio(audio, *, sample_rate):
    return trim_to_speech_activity(
        audio,
        sample_rate=sample_rate,
        profile=ASR_AUDIO_PROFILE_DICTATION,
    )


def _request_language(language_mode, language_override):
    if language_override is not None:
        return language_override
    return dictation_asr_language(language_mode)


def dictation_transcribe_request(
    audio,
    *,
    model_repo,
    sample_rate=None,
    initial_prompt=None,
    language_mode=DICTATION_LANGUAGE_ENGLISH,
    language_override=None,
    profile=None,
    audio_duration_seconds=None,
):
    resolved_profile = _resolved_transcribe_profile(profile, audio_duration_seconds)
    return TranscribeRequest(
        audio=audio,
        model_repo=model_repo,
        sample_rate=sample_rate,
        language=_request_language(language_mode, language_override),
        decode_mode=dictation_decode_mode(resolved_profile),
        initial_prompt=initial_prompt,
        priority=ASR_PRIORITY_HIGH,
        options=dictation_transcribe_options(resolved_profile),
    )


def dictation_transcribe_kwargs(
    *,
    beam_available=True,
    initial_prompt=None,
    language_mode=DICTATION_LANGUAGE_ENGLISH,
    language_override=None,
    profile=None,
    audio_duration_seconds=None,
):
    resolved_profile = _resolved_transcribe_profile(profile, audio_duration_seconds)
    kwargs = {
        "language": _request_language(language_mode, language_override),
        "initial_prompt": initial_prompt,
    }
    kwargs.update(dictation_transcribe_options(resolved_profile))
    kwargs.update(
        transcribe_decode_kwargs(
            dictation_decode_mode(resolved_profile),
            beam_available=beam_available,
        )
    )
    return kwargs


def dictation_decode_label(
    *,
    beam_available=True,
    profile=None,
    audio_duration_seconds=None,
):
    resolved_profile = _resolved_transcribe_profile(profile, audio_duration_seconds)
    return decode_diagnostics_label(
        dictation_decode_mode(resolved_profile),
        beam_available=beam_available,
    )
