"""Processing-time estimates for dictation HUD progress."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from dictation_language import DICTATION_LANGUAGE_ENGLISH, DICTATION_LANGUAGE_ENGLISH_RUSSIAN


DICTATION_PROCESSING_STATS_SETTINGS_KEY = "dictation_processing_stats"
DICTATION_PROCESSING_STATS_VERSION_SETTINGS_KEY = "dictation_processing_stats_version"
DICTATION_PROCESSING_STATS_VERSION = 2
DICTATION_PROCESSING_ESTIMATE_DEFAULT_SCALE = 1.0
DICTATION_PROCESSING_ESTIMATE_MIN_SCALE = 0.2
DICTATION_PROCESSING_ESTIMATE_MAX_SCALE = 3.0
DICTATION_PROCESSING_ESTIMATE_MIN_SAMPLE_AUDIO_SECONDS = 1.0
DICTATION_PROCESSING_ESTIMATE_MIN_EXPECTED_SECONDS = 0.25
DICTATION_MODE_ESTIMATE_PRIOR_SECONDS = 2.0
DICTATION_MODE_ESTIMATE_HISTORY_SECONDS = 24.0
DICTATION_REWARM_EXTRA_DEFAULT_SECONDS = 18.0
DICTATION_REWARM_EXTRA_MIN_SECONDS = 4.0
DICTATION_REWARM_EXTRA_MAX_SECONDS = 30.0
DICTATION_SERVER_START_EXTRA_SECONDS = 5.0
DICTATION_IDLE_REWARM_THRESHOLD_SECONDS = 10.0 * 60.0
DICTATION_IDLE_REWARM_EXTRA_SECONDS = 1.5
DICTATION_REWARM_EXTRA_SMOOTHING = 0.35
DICTATION_TURBO_PROCESSING_ESTIMATE_SCALE = 0.42
DICTATION_TURBO_PROCESSING_ESTIMATE_MIN_SECONDS = 1.0


@dataclass(frozen=True)
class DictationProcessingWarmupEstimate:
    extra_seconds: float
    reason: str
    idle_seconds: float | None = None
    server_healthy: bool | None = None


def clamp_dictation_rewarm_extra_seconds(value):
    try:
        extra = float(value)
    except (TypeError, ValueError):
        extra = DICTATION_REWARM_EXTRA_DEFAULT_SECONDS
    return max(
        DICTATION_REWARM_EXTRA_MIN_SECONDS,
        min(DICTATION_REWARM_EXTRA_MAX_SECONDS, extra),
    )


def _clamp(value, low, high):
    return min(high, max(low, float(value)))


def _safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _safe_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def clamp_dictation_processing_estimate_scale(value):
    try:
        scale = float(value)
    except (TypeError, ValueError):
        scale = DICTATION_PROCESSING_ESTIMATE_DEFAULT_SCALE
    return _clamp(
        scale,
        DICTATION_PROCESSING_ESTIMATE_MIN_SCALE,
        DICTATION_PROCESSING_ESTIMATE_MAX_SCALE,
    )


def dictation_processing_stats_key(model_key, language_mode=None):
    model_key = str(model_key or "").strip()
    if not model_key:
        return ""
    if language_mode in {DICTATION_LANGUAGE_ENGLISH, DICTATION_LANGUAGE_ENGLISH_RUSSIAN}:
        return f"{model_key}:{language_mode}"
    return model_key


def observed_dictation_processing_seconds(result, *, route, fallback_seconds):
    if route == "server":
        timing = result.get("_server_timing") if isinstance(result, dict) else None
        value = timing.get("processing_seconds") if isinstance(timing, dict) else None
    elif route == "in_process":
        value = fallback_seconds
    else:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if math.isfinite(seconds) and seconds > 0.0 else None


def _legacy_totals_from_scale(*, scale, sample_count):
    if sample_count <= 0:
        return 0.0, 0.0
    expected_seconds = float(sample_count) * DICTATION_PROCESSING_ESTIMATE_MIN_SAMPLE_AUDIO_SECONDS
    elapsed_seconds = clamp_dictation_processing_estimate_scale(scale) * expected_seconds
    return expected_seconds, elapsed_seconds


def normalize_dictation_processing_stats(value):
    if not isinstance(value, dict):
        return {}
    result = {}
    for model_key, raw in value.items():
        model_key = str(model_key or "").strip()
        if not model_key:
            continue
        if not isinstance(raw, dict):
            raw = {}
        sample_count = max(0, _safe_int(raw.get("sample_count"), 0))
        total_expected_seconds = max(
            0.0,
            _safe_float(raw.get("total_expected_seconds"), 0.0),
        )
        total_elapsed_seconds = max(
            0.0,
            _safe_float(raw.get("total_elapsed_seconds"), 0.0),
        )
        total_audio_seconds = max(
            0.0,
            _safe_float(raw.get("total_audio_seconds"), 0.0),
        )
        scale = clamp_dictation_processing_estimate_scale(
            raw.get("estimate_scale", DICTATION_PROCESSING_ESTIMATE_DEFAULT_SCALE)
        )
        if total_expected_seconds > 0.0 and total_elapsed_seconds > 0.0:
            scale = total_elapsed_seconds / total_expected_seconds
        result[model_key] = {
            "estimate_scale": clamp_dictation_processing_estimate_scale(scale),
            "sample_count": sample_count,
            "total_audio_seconds": total_audio_seconds,
            "total_expected_seconds": total_expected_seconds,
            "total_elapsed_seconds": total_elapsed_seconds,
        }
    return result


def dictation_processing_stats_from_settings(settings):
    if not isinstance(settings, dict):
        return {}
    if settings.get(DICTATION_PROCESSING_STATS_VERSION_SETTINGS_KEY) != DICTATION_PROCESSING_STATS_VERSION:
        return {}
    return normalize_dictation_processing_stats(settings.get(DICTATION_PROCESSING_STATS_SETTINGS_KEY))


def legacy_dictation_request_lower_bound(stats):
    normalized = normalize_dictation_processing_stats(stats)
    return max(
        (record["sample_count"] for key, record in normalized.items() if ":" not in key),
        default=0,
    )


def dictation_estimate_scale_for_model(stats, model_key, *, language_mode=None):
    key = dictation_processing_stats_key(model_key, language_mode)
    if not key:
        return DICTATION_PROCESSING_ESTIMATE_DEFAULT_SCALE
    normalized = normalize_dictation_processing_stats(stats)
    return normalized.get(key, {}).get(
        "estimate_scale",
        DICTATION_PROCESSING_ESTIMATE_DEFAULT_SCALE,
    )


def update_dictation_model_estimate_scale(
    stats,
    model_key,
    *,
    audio_duration_seconds,
    expected_seconds,
    elapsed_seconds,
    language_mode=None,
):
    model_key = dictation_processing_stats_key(model_key, language_mode)
    normalized = normalize_dictation_processing_stats(stats)
    if not model_key:
        return normalized
    try:
        audio_duration = float(audio_duration_seconds)
        expected = float(expected_seconds)
        elapsed = float(elapsed_seconds)
    except (TypeError, ValueError):
        return normalized
    if (
        audio_duration < DICTATION_PROCESSING_ESTIMATE_MIN_SAMPLE_AUDIO_SECONDS
        or expected < DICTATION_PROCESSING_ESTIMATE_MIN_EXPECTED_SECONDS
        or elapsed <= 0.0
    ):
        return normalized

    sample_scale = clamp_dictation_processing_estimate_scale(elapsed / expected)
    mode_specific = language_mode in {DICTATION_LANGUAGE_ENGLISH, DICTATION_LANGUAGE_ENGLISH_RUSSIAN}
    prior_seconds = DICTATION_MODE_ESTIMATE_PRIOR_SECONDS if mode_specific else 0.0
    current = normalized.get(
        model_key,
        {
            "estimate_scale": DICTATION_PROCESSING_ESTIMATE_DEFAULT_SCALE,
            "sample_count": 0,
            "total_audio_seconds": 0.0,
            "total_expected_seconds": prior_seconds,
            "total_elapsed_seconds": prior_seconds,
        },
    )
    old_count = int(current.get("sample_count", 0))
    total_expected_seconds = float(current.get("total_expected_seconds") or 0.0)
    total_elapsed_seconds = float(current.get("total_elapsed_seconds") or 0.0)
    if total_expected_seconds <= 0.0 and old_count > 0:
        total_expected_seconds, total_elapsed_seconds = _legacy_totals_from_scale(
            scale=float(current.get("estimate_scale", DICTATION_PROCESSING_ESTIMATE_DEFAULT_SCALE)),
            sample_count=old_count,
        )
    total_audio_seconds = float(current.get("total_audio_seconds") or 0.0) + audio_duration
    total_expected_seconds += expected
    total_elapsed_seconds += sample_scale * expected
    if mode_specific and total_expected_seconds > DICTATION_MODE_ESTIMATE_HISTORY_SECONDS:
        weight = DICTATION_MODE_ESTIMATE_HISTORY_SECONDS / total_expected_seconds
        total_expected_seconds *= weight
        total_elapsed_seconds *= weight
    estimate_scale = total_elapsed_seconds / total_expected_seconds
    normalized[model_key] = {
        "estimate_scale": clamp_dictation_processing_estimate_scale(estimate_scale),
        "sample_count": old_count + 1,
        "total_audio_seconds": total_audio_seconds,
        "total_expected_seconds": total_expected_seconds,
        "total_elapsed_seconds": total_elapsed_seconds,
    }
    return normalized


def dictation_processing_stats_to_settings(stats):
    return {
        DICTATION_PROCESSING_STATS_SETTINGS_KEY: normalize_dictation_processing_stats(stats),
        DICTATION_PROCESSING_STATS_VERSION_SETTINGS_KEY: DICTATION_PROCESSING_STATS_VERSION,
    }


def estimated_dictation_processing_seconds(*, model_key, base_seconds):
    try:
        estimate = max(0.0, float(base_seconds))
    except (TypeError, ValueError):
        estimate = 0.0
    if model_key == "turbo":
        return max(
            DICTATION_TURBO_PROCESSING_ESTIMATE_MIN_SECONDS,
            estimate * DICTATION_TURBO_PROCESSING_ESTIMATE_SCALE,
        )
    return estimate


def estimated_dictation_rewarm_extra_seconds(
    *,
    model_loaded,
    server_healthy=True,
    warmup_started_at=None,
    now_monotonic=None,
    last_asr_completed_wall_time=None,
    now_wall_time=None,
    rewarm_extra_seconds=DICTATION_REWARM_EXTRA_DEFAULT_SECONDS,
    idle_threshold_seconds=DICTATION_IDLE_REWARM_THRESHOLD_SECONDS,
    idle_extra_seconds=DICTATION_IDLE_REWARM_EXTRA_SECONDS,
):
    rewarm_extra = clamp_dictation_rewarm_extra_seconds(rewarm_extra_seconds)
    reasons = []
    extra_seconds = 0.0
    idle_seconds = None

    effective_model_loaded = bool(model_loaded) and server_healthy is not False

    if server_healthy is False:
        extra_seconds += DICTATION_SERVER_START_EXTRA_SECONDS
        reasons.append("server_start")

    if not effective_model_loaded:
        pending_extra = rewarm_extra
        if warmup_started_at is not None and now_monotonic is not None:
            try:
                warmup_elapsed = max(0.0, float(now_monotonic) - float(warmup_started_at))
                pending_extra = max(
                    DICTATION_REWARM_EXTRA_MIN_SECONDS,
                    rewarm_extra - warmup_elapsed,
                )
            except (TypeError, ValueError):
                pending_extra = rewarm_extra
        extra_seconds += pending_extra
        reasons.append("warmup_pending" if not model_loaded else "server_rewarm")
    elif last_asr_completed_wall_time is not None:
        now_wall_time = time.time() if now_wall_time is None else now_wall_time
        try:
            idle_seconds = max(
                0.0,
                float(now_wall_time) - float(last_asr_completed_wall_time),
            )
        except (TypeError, ValueError):
            idle_seconds = None
        if idle_seconds is not None and idle_seconds >= idle_threshold_seconds:
            extra_seconds += max(0.0, float(idle_extra_seconds))
            reasons.append("idle_rewarm")

    return DictationProcessingWarmupEstimate(
        extra_seconds=max(0.0, extra_seconds),
        reason="+".join(reasons) if reasons else "warm",
        idle_seconds=idle_seconds,
        server_healthy=server_healthy,
    )


def updated_dictation_rewarm_extra_seconds(
    current_extra_seconds,
    expected_without_rewarm_seconds,
    actual_processing_seconds,
    *,
    smoothing=DICTATION_REWARM_EXTRA_SMOOTHING,
):
    current = clamp_dictation_rewarm_extra_seconds(current_extra_seconds)
    try:
        expected_without_rewarm = max(0.0, float(expected_without_rewarm_seconds))
        actual_processing = max(0.0, float(actual_processing_seconds))
    except (TypeError, ValueError):
        return current
    observed_extra = max(0.0, actual_processing - expected_without_rewarm)
    observed_extra = min(DICTATION_REWARM_EXTRA_MAX_SECONDS, observed_extra)
    smoothing = max(0.0, min(1.0, float(smoothing)))
    return clamp_dictation_rewarm_extra_seconds(
        current + (observed_extra - current) * smoothing
    )
