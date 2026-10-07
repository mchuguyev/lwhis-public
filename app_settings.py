"""Domain-split settings storage for the monolith-to-two-app migration."""

from __future__ import annotations

import json
from pathlib import Path

from dictation_debug import DICTATION_DEBUG_SETTINGS_KEY, DICTATION_DEBUG_USER_SET_SETTINGS_KEY
from dictation_processing_estimate import (
    DICTATION_PROCESSING_STATS_SETTINGS_KEY,
    DICTATION_PROCESSING_STATS_VERSION_SETTINGS_KEY,
)


LEGACY_SETTINGS_NAME = "settings.json"
DICTATION_SETTINGS_NAME = "settings.dictation.json"
LIVE_SETTINGS_NAME = "settings.live.json"
SHARED_SETTINGS_NAME = "settings.shared.json"
LIVE_PROCESSING_STATS_SETTINGS_KEY = "live_processing_stats"
DICTATION_PROCESSED_REQUESTS_SETTINGS_KEY = "dictation_processed_requests"

DICTATION_SETTINGS_KEYS = frozenset({
    "mic_index",
    "dictation_input_index",
    "dictation_input_device",
    "dictation_model_key",
    "audio_mode",
    DICTATION_PROCESSING_STATS_SETTINGS_KEY,
    DICTATION_PROCESSING_STATS_VERSION_SETTINGS_KEY,
    DICTATION_PROCESSED_REQUESTS_SETTINGS_KEY,
    DICTATION_DEBUG_SETTINGS_KEY,
    DICTATION_DEBUG_USER_SET_SETTINGS_KEY,
})

LIVE_SETTINGS_KEYS = frozenset({
    "model",
    "live_input_index",
    "keep_wav_files",
    "live_language",
    "live_quality",
    "live_chunk_seconds",
    "live_overlap_seconds",
    "live_decode_mode",
    "live_capture_mode",
    "live_include_microphone",
    "live_microphone_mode",
    "live_sidebar_visible",
    "live_window_frame",
    "glossary_window_frame",
    LIVE_PROCESSING_STATS_SETTINGS_KEY,
    "save_full_retranscribe",
})

SHARED_SETTINGS_KEYS = frozenset({
    "prompt_glossary_terms",
    "prompt_glossary_candidates",
    "prompt_glossary_dismissed_terms",
})


def normalized_processed_requests(value):
    if isinstance(value, bool):
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _read_json(path):
    try:
        if Path(path).exists():
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        return {}
    return {}


def _write_json_atomic(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(path)


def _pick(payload, keys):
    return {key: payload[key] for key in keys if key in payload}


def split_app_settings(payload):
    payload = payload or {}
    return {
        "dictation": _pick(payload, DICTATION_SETTINGS_KEYS),
        "live": _pick(payload, LIVE_SETTINGS_KEYS),
        "shared": _pick(payload, SHARED_SETTINGS_KEYS),
    }


def _read_settings_group(root):
    root = Path(root)
    merged = {}
    for name in (
        LEGACY_SETTINGS_NAME,
        DICTATION_SETTINGS_NAME,
        LIVE_SETTINGS_NAME,
        SHARED_SETTINGS_NAME,
    ):
        merged.update(_read_json(root / name))
    return merged


def load_app_settings(root, *, legacy_root=None):
    merged = {}
    if legacy_root is not None and Path(legacy_root) != Path(root):
        merged.update(_read_settings_group(legacy_root))
    merged.update(_read_settings_group(root))
    return merged


def save_app_settings(root, payload):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    split = split_app_settings(payload)
    _write_json_atomic(root / DICTATION_SETTINGS_NAME, split["dictation"])
    _write_json_atomic(root / LIVE_SETTINGS_NAME, split["live"])
    _write_json_atomic(root / SHARED_SETTINGS_NAME, split["shared"])
