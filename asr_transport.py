"""JSON transport helpers for the local ASR API."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import numpy as np

from asr import TranscribeRequest


ASR_API_VERSION = 1
_AUDIO_KIND_FLOAT32_MONO = "float32_mono"
_AUDIO_KIND_PATH = "path"


def _json_safe(value: Any):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _audio_to_payload(audio):
    if isinstance(audio, (str, Path)):
        return {
            "kind": _AUDIO_KIND_PATH,
            "path": str(audio),
        }
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    return {
        "kind": _AUDIO_KIND_FLOAT32_MONO,
        "dtype": "float32",
        "samples": int(arr.size),
        "data_b64": base64.b64encode(arr.tobytes()).decode("ascii"),
    }


def _audio_from_payload(payload):
    kind = (payload or {}).get("kind")
    if kind == _AUDIO_KIND_PATH:
        return str(payload.get("path") or "")
    if kind != _AUDIO_KIND_FLOAT32_MONO:
        raise ValueError(f"Unsupported ASR audio payload kind: {kind}")
    data = base64.b64decode(str(payload.get("data_b64") or ""))
    audio = np.frombuffer(data, dtype=np.float32).copy()
    samples = int(payload.get("samples") or audio.size)
    return audio[:samples]


def request_to_payload(request: TranscribeRequest):
    return {
        "api_version": ASR_API_VERSION,
        "audio": _audio_to_payload(request.audio),
        "model_repo": request.model_repo,
        "sample_rate": request.sample_rate,
        "language": request.language,
        "decode_mode": request.decode_mode,
        "initial_prompt": request.initial_prompt,
        "priority": request.priority,
        "request_id": request.request_id,
        "options": _json_safe(dict(request.options or {})),
    }


def request_from_payload(payload) -> TranscribeRequest:
    payload = payload or {}
    version = int(payload.get("api_version") or 0)
    if version != ASR_API_VERSION:
        raise ValueError(f"Unsupported ASR API version: {version}")
    return TranscribeRequest(
        audio=_audio_from_payload(payload.get("audio") or {}),
        model_repo=str(payload.get("model_repo") or ""),
        sample_rate=payload.get("sample_rate"),
        language=payload.get("language"),
        decode_mode=payload.get("decode_mode"),
        initial_prompt=payload.get("initial_prompt"),
        priority=str(payload.get("priority") or "bulk"),
        request_id=payload.get("request_id"),
        options=payload.get("options") or {},
    )


def result_to_payload(result):
    return {
        "api_version": ASR_API_VERSION,
        "result": _json_safe(result or {}),
    }


def result_from_payload(payload):
    payload = payload or {}
    version = int(payload.get("api_version") or 0)
    if version != ASR_API_VERSION:
        raise ValueError(f"Unsupported ASR API version: {version}")
    return payload.get("result") or {}
