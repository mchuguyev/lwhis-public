"""Processing-time estimates for dictation HUD progress."""

from __future__ import annotations

import time
from dataclasses import dataclass


DICTATION_REWARM_EXTRA_DEFAULT_SECONDS = 18.0
DICTATION_REWARM_EXTRA_MIN_SECONDS = 4.0
DICTATION_REWARM_EXTRA_MAX_SECONDS = 30.0
DICTATION_SERVER_START_EXTRA_SECONDS = 5.0
DICTATION_IDLE_REWARM_THRESHOLD_SECONDS = 60.0 * 60.0
DICTATION_IDLE_REWARM_FULL_SECONDS = 8.0 * 60.0 * 60.0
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


def wall_times_are_different_local_days(
    previous_wall_time,
    current_wall_time,
    *,
    localtime=time.localtime,
):
    try:
        previous = localtime(float(previous_wall_time))
        current = localtime(float(current_wall_time))
    except (TypeError, ValueError, OSError, OverflowError):
        return False
    return (previous.tm_year, previous.tm_yday) != (current.tm_year, current.tm_yday)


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
    idle_full_seconds=DICTATION_IDLE_REWARM_FULL_SECONDS,
    localtime=time.localtime,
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
        if wall_times_are_different_local_days(
            last_asr_completed_wall_time,
            now_wall_time,
            localtime=localtime,
        ):
            extra_seconds += rewarm_extra
            reasons.append("new_day_rewarm")
        elif idle_seconds is not None and idle_seconds >= idle_threshold_seconds:
            ramp_span = max(1.0, float(idle_full_seconds) - float(idle_threshold_seconds))
            idle_fraction = min(1.0, (idle_seconds - float(idle_threshold_seconds)) / ramp_span)
            extra_seconds += max(
                DICTATION_REWARM_EXTRA_MIN_SECONDS,
                rewarm_extra * idle_fraction,
            )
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
