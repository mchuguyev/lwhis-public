"""Audio device query helpers for Dictation startup."""

from __future__ import annotations

import threading


def query_devices_with_timeout(query_devices, *, timeout_seconds, fallback=None, log=None):
    fallback_devices = list(fallback or [])
    result = []
    errors = []

    def run_query():
        try:
            result.append(query_devices())
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run_query, name="lwhis-audio-device-query", daemon=True)
    thread.start()
    thread.join(max(0.0, float(timeout_seconds)))

    if thread.is_alive():
        if log is not None:
            log(f"[dictation] audio device query timed out after {float(timeout_seconds):g}s")
        return fallback_devices, False

    if errors:
        if log is not None:
            log(f"[dictation] audio device query failed: {errors[0]}")
        return fallback_devices, False

    try:
        return list(result[0] or []), True
    except Exception as exc:
        if log is not None:
            log(f"[dictation] audio device query result invalid: {exc}")
        return fallback_devices, False
