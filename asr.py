"""Typed ASR contract and routing for all LWhis transcription paths."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Any, Mapping

from live_decode import DEFAULT_LIVE_DECODE, transcribe_decode_kwargs


ASR_PRIORITY_HIGH = "high"
ASR_PRIORITY_BULK = "bulk"
_LAST_TRANSCRIBE_ROUTE = None
_IN_PROCESS_LOCK = threading.RLock()


@dataclass(frozen=True)
class TranscribeRequest:
    audio: Any
    model_repo: str
    sample_rate: int | None = None
    language: str | None = None
    decode_mode: str | None = None
    initial_prompt: str | None = None
    priority: str = ASR_PRIORITY_BULK
    request_id: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict)


def _beam_available(backend):
    capability = getattr(backend, "beam_search_available", None)
    if callable(capability):
        return bool(capability())
    return True


def beam_search_available(*, backend=None):
    """Return whether the active backend supports beam-search decoding."""
    return _beam_available(backend or _default_backend())


def backend_info(*, backend=None):
    """Return backend diagnostics without making UI callers import backend modules."""
    active_backend = backend or _default_backend()
    capability = getattr(active_backend, "backend_info", None)
    if callable(capability):
        return capability()
    return {"beam_search_available": beam_search_available(backend=active_backend)}


def last_transcribe_route():
    """Return the route used by the latest transcribe call in this process."""
    return _LAST_TRANSCRIBE_ROUTE


def _default_backend():
    import whisper_backend

    return whisper_backend


def _default_client():
    from asr_client import ASRClient
    from asr_server_process import asr_server_endpoint

    return ASRClient(asr_server_endpoint())


def _ensure_server_running():
    from asr_server_process import ensure_asr_server_running

    return ensure_asr_server_running()


def _server_mode_enabled(use_server, *, backend):
    if use_server is not None:
        return bool(use_server)
    if backend is not None:
        return False
    value = os.environ.get("LWHIS_ASR_DISABLE_SERVER", "").strip().lower()
    return value not in {"1", "true", "yes", "on"}


def transcribe_in_process(request: TranscribeRequest, *, backend=None):
    backend = backend or _default_backend()
    kwargs = {
        "path_or_hf_repo": request.model_repo,
        "language": request.language,
        "initial_prompt": request.initial_prompt,
    }
    kwargs.update(dict(request.options or {}))
    kwargs.update(
        transcribe_decode_kwargs(
            request.decode_mode or DEFAULT_LIVE_DECODE,
            beam_available=_beam_available(backend),
        )
    )
    # Fallback and model warmup share the backend's process-wide model cache.
    with _IN_PROCESS_LOCK:
        return backend.transcribe(request.audio, **kwargs)


def loaded_model_repo(*, backend=None, client=None, use_server=None):
    """Return the currently loaded ASR model repo, when it can be observed."""
    if _server_mode_enabled(use_server, backend=backend):
        active_client = client or _default_client()
        state = active_client.model_state()
        return state.get("loaded_model_repo")
    active_backend = backend or _default_backend()
    loaded = getattr(active_backend, "loaded_model_repo", None)
    if callable(loaded):
        return loaded()
    return None


def cancel_request(request_id, *, client=None):
    """Request pending-only cancellation; never start a server or local fallback."""
    active_client = client or _default_client()
    try:
        return active_client.cancel_request(request_id)
    finally:
        if client is None:
            active_client.close()


def transcribe(
    request: TranscribeRequest,
    *,
    backend=None,
    client=None,
    use_server=None,
    ensure_server_running=None,
):
    global _LAST_TRANSCRIBE_ROUTE
    if _server_mode_enabled(use_server, backend=backend):
        try:
            ensure = ensure_server_running or _ensure_server_running
            ready = ensure()
        except Exception:
            ready = False
        if ready:
            active_client = client or _default_client()
            try:
                result = active_client.transcribe(request)
            except Exception as exc:
                if not getattr(exc, "safe_to_fallback", False):
                    _LAST_TRANSCRIBE_ROUTE = "server_error"
                    raise
            else:
                _LAST_TRANSCRIBE_ROUTE = "server"
                return result
        _LAST_TRANSCRIBE_ROUTE = "in_process_fallback"
    else:
        _LAST_TRANSCRIBE_ROUTE = "in_process"
    result = transcribe_in_process(request, backend=backend)
    return result
