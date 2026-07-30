"""Transcription backend boundary for LWhis.

This module keeps backend selection and capability checks out of UI/session code.
It currently delegates to the installed ``mlx_whisper`` package. Beam Search is
reported unavailable until the backend route is made reproducible and verified.
"""

from __future__ import annotations

import importlib.metadata
from dataclasses import dataclass

try:
    from vendor import mlx_whisper_beam as _backend

    _BACKEND_NAME = "mlx_whisper_beam"
    _BEAM_SEARCH_AVAILABLE = True
except Exception:  # pragma: no cover - fallback for broken vendored installs
    import mlx_whisper as _backend

    _BACKEND_NAME = "mlx_whisper"
    _BEAM_SEARCH_AVAILABLE = False


@dataclass(frozen=True)
class WhisperBackendInfo:
    name: str
    module_path: str
    version: str
    beam_search_available: bool


def _package_version():
    version = getattr(_backend, "__version__", "")
    if version:
        return str(version)
    if _BACKEND_NAME == "mlx_whisper":
        try:
            return importlib.metadata.version("mlx-whisper")
        except importlib.metadata.PackageNotFoundError:
            return "unknown"
    return "unknown"


def backend_info():
    return WhisperBackendInfo(
        name=_BACKEND_NAME,
        module_path=str(getattr(_backend, "__file__", "")),
        version=_package_version(),
        beam_search_available=beam_search_available(),
    )


def backend_name():
    info = backend_info()
    return f"{info.name} {info.version}"


def beam_search_available():
    return _BEAM_SEARCH_AVAILABLE


def transcribe(*args, **kwargs):
    return _backend.transcribe(*args, **kwargs)


def loaded_model_repo():
    """Return the currently loaded backend model repo/path, when known."""
    holder = getattr(getattr(_backend, "transcribe", None), "__globals__", {}).get("ModelHolder")
    return getattr(holder, "model_path", None)


def clear_model_cache():
    """Release the currently loaded backend model, when the backend supports it."""
    holder = getattr(getattr(_backend, "transcribe", None), "__globals__", {}).get("ModelHolder")
    clear_model = getattr(holder, "clear_model", None)
    if callable(clear_model):
        clear_model()
        return True
    return False
