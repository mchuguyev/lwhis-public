"""Transport helpers for the local ASR API."""

from __future__ import annotations

import base64
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from asr import TranscribeRequest


ASR_API_VERSION = 1
ASR_TRANSPORT_JSON_BASE64 = "json_base64"
ASR_TRANSPORT_BINARY = "binary"
DEFAULT_ASR_TRANSPORT = ASR_TRANSPORT_BINARY
ASR_BINARY_CONTENT_TYPE = "application/vnd.lwhis.asr+binary"
ASR_JSON_CONTENT_TYPE = "application/json"
_BINARY_MAGIC = b"LWHISASR1\n"
_AUDIO_KIND_FLOAT32_MONO = "float32_mono"
_AUDIO_KIND_FLOAT32_MONO_BINARY = "float32_mono_binary"
_AUDIO_KIND_PATH = "path"


def normalize_asr_transport_mode(value):
    key = str(value or "").strip().lower().replace("-", "_")
    if key in {"json", "base64", "json_base64"}:
        return ASR_TRANSPORT_JSON_BASE64
    if key in {"binary", "binary_audio"}:
        return ASR_TRANSPORT_BINARY
    return DEFAULT_ASR_TRANSPORT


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


def _audio_to_binary_header(audio):
    if isinstance(audio, (str, Path)):
        return {
            "kind": _AUDIO_KIND_PATH,
            "path": str(audio),
        }, b""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    contiguous = np.ascontiguousarray(arr.astype("<f4", copy=False))
    return {
        "kind": _AUDIO_KIND_FLOAT32_MONO_BINARY,
        "dtype": "float32",
        "samples": int(contiguous.size),
        "byte_order": "little",
    }, contiguous.tobytes()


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


def _audio_from_binary_payload(payload, audio_bytes):
    kind = (payload or {}).get("kind")
    if kind == _AUDIO_KIND_PATH:
        return str(payload.get("path") or "")
    if kind != _AUDIO_KIND_FLOAT32_MONO_BINARY:
        raise ValueError(f"Unsupported ASR binary audio payload kind: {kind}")
    audio = np.frombuffer(audio_bytes or b"", dtype="<f4").astype(np.float32, copy=True)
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


def _request_metadata_payload(request: TranscribeRequest, *, audio):
    return {
        "api_version": ASR_API_VERSION,
        "audio": audio,
        "model_repo": request.model_repo,
        "sample_rate": request.sample_rate,
        "language": request.language,
        "decode_mode": request.decode_mode,
        "initial_prompt": request.initial_prompt,
        "priority": request.priority,
        "request_id": request.request_id,
        "options": _json_safe(dict(request.options or {})),
    }


def request_to_binary_payload(request: TranscribeRequest):
    audio_payload, audio_bytes = _audio_to_binary_header(request.audio)
    header = _request_metadata_payload(request, audio=audio_payload)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return _BINARY_MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + audio_bytes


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


def request_from_binary_payload(payload) -> TranscribeRequest:
    data = bytes(payload or b"")
    if not data.startswith(_BINARY_MAGIC):
        raise ValueError("Invalid ASR binary payload magic")
    header_start = len(_BINARY_MAGIC) + 4
    if len(data) < header_start:
        raise ValueError("Invalid ASR binary payload header")
    header_len = struct.unpack("<I", data[len(_BINARY_MAGIC):header_start])[0]
    header_end = header_start + header_len
    if len(data) < header_end:
        raise ValueError("Invalid ASR binary payload length")
    header = json.loads(data[header_start:header_end].decode("utf-8"))
    version = int(header.get("api_version") or 0)
    if version != ASR_API_VERSION:
        raise ValueError(f"Unsupported ASR API version: {version}")
    return TranscribeRequest(
        audio=_audio_from_binary_payload(header.get("audio") or {}, data[header_end:]),
        model_repo=str(header.get("model_repo") or ""),
        sample_rate=header.get("sample_rate"),
        language=header.get("language"),
        decode_mode=header.get("decode_mode"),
        initial_prompt=header.get("initial_prompt"),
        priority=str(header.get("priority") or "bulk"),
        request_id=header.get("request_id"),
        options=header.get("options") or {},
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
