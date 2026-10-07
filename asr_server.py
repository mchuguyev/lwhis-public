"""Loopback HTTP ASR server."""

from __future__ import annotations

import json
import hashlib
import os
import select
import socket
import threading
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from asr_server_process import configure_asr_tracker_executable
from common_package import load_common_module

capture_runtime_identity = load_common_module("runtime_identity").capture_runtime_identity

configure_asr_tracker_executable()

import asr
from asr_scheduler import (
    ASRRequestScheduler,
    ASRQueueFullError,
    ASRQueueTimeoutError,
    ASRRequestCancelledError,
)
from asr_request_registry import ASRRequestRegistry
from asr_transport import (
    ASR_BINARY_CONTENT_TYPE,
    request_from_binary_payload,
    request_from_payload,
    result_to_payload,
)


DEFAULT_ASR_HOST = "127.0.0.1"
DEFAULT_ASR_PORT = 17654
DEFAULT_MODEL_CACHE_IDLE_UNLOAD_SECONDS = 10 * 60.0
_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_EXECUTION_LOCK = threading.RLock()
_MODEL_CACHE_LAST_USED_AT = None
_MODEL_CACHE_IDLE_TIMER = None


def _model_cache_idle_unload_seconds():
    value = os.environ.get("LWHIS_ASR_MODEL_IDLE_UNLOAD_SECONDS")
    if value is None:
        return DEFAULT_MODEL_CACHE_IDLE_UNLOAD_SECONDS
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return DEFAULT_MODEL_CACHE_IDLE_UNLOAD_SECONDS


def _clear_mlx_cache_after_request_enabled():
    value = os.environ.get("LWHIS_ASR_CLEAR_MLX_CACHE_AFTER_REQUEST")
    if value is None:
        return True
    return str(value).strip().lower() not in {"0", "false", "no", "off"}


def _clear_mlx_cache():
    try:
        import mlx.core as mx
    except Exception:
        return
    clear_cache = getattr(mx, "clear_cache", None)
    if callable(clear_cache):
        try:
            clear_cache()
        except Exception:
            pass
    reset_peak = getattr(mx, "reset_peak_memory", None)
    if callable(reset_peak):
        try:
            reset_peak()
        except Exception:
            pass


def _backend_loaded_model_repo(*, backend=None):
    active_backend = backend
    if active_backend is None:
        try:
            import whisper_backend
        except Exception:
            return None
        active_backend = whisper_backend
    loaded = getattr(active_backend, "loaded_model_repo", None)
    if callable(loaded):
        try:
            return loaded()
        except Exception:
            return None
    return None


def _clear_backend_model_cache(*, backend=None):
    active_backend = backend
    if active_backend is None:
        try:
            import whisper_backend
        except Exception:
            _clear_mlx_cache()
            return False
        active_backend = whisper_backend
    clear_model = getattr(active_backend, "clear_model_cache", None)
    cleared = False
    if callable(clear_model):
        try:
            cleared = bool(clear_model())
        except Exception:
            cleared = False
    _clear_mlx_cache()
    return cleared


def _clear_stale_model_cache_before_request(request, *, backend=None):
    loaded_model_repo = _backend_loaded_model_repo(backend=backend)
    if not loaded_model_repo or loaded_model_repo == request.model_repo:
        return False
    return _clear_backend_model_cache(backend=backend)


def _unload_model_cache(*, backend=None):
    with _MODEL_EXECUTION_LOCK:
        return _unload_model_cache_exclusive(backend=backend)


def _unload_model_cache_exclusive(*, backend=None):
    try:
        cleared = _clear_backend_model_cache(backend=backend)
    finally:
        with _MODEL_CACHE_LOCK:
            global _MODEL_CACHE_IDLE_TIMER, _MODEL_CACHE_LAST_USED_AT
            if _MODEL_CACHE_IDLE_TIMER is not None:
                _MODEL_CACHE_IDLE_TIMER.cancel()
                _MODEL_CACHE_IDLE_TIMER = None
            _MODEL_CACHE_LAST_USED_AT = None
    return cleared


def _backend_model_state(*, backend=None):
    active_backend = backend
    if active_backend is None:
        try:
            import whisper_backend
        except Exception:
            return {"loaded_model_repo": None}
        active_backend = whisper_backend
    loaded_model_repo = getattr(active_backend, "loaded_model_repo", None)
    if callable(loaded_model_repo):
        try:
            return {"loaded_model_repo": loaded_model_repo()}
        except Exception:
            return {"loaded_model_repo": None}
    return {"loaded_model_repo": None}


def _clear_idle_model_cache_if_stale(*, now=None):
    with _MODEL_EXECUTION_LOCK:
        return _clear_idle_model_cache_if_stale_exclusive(now=now)


def _clear_idle_model_cache_if_stale_exclusive(*, now=None):
    global _MODEL_CACHE_IDLE_TIMER
    idle_seconds = _model_cache_idle_unload_seconds()
    if idle_seconds <= 0:
        return False
    now = time.monotonic() if now is None else float(now)
    with _MODEL_CACHE_LOCK:
        last_used_at = _MODEL_CACHE_LAST_USED_AT
        if last_used_at is None or now - last_used_at < idle_seconds:
            return False
        _MODEL_CACHE_IDLE_TIMER = None
    return _clear_backend_model_cache()


def _schedule_model_cache_idle_unload(*, now=None):
    global _MODEL_CACHE_LAST_USED_AT, _MODEL_CACHE_IDLE_TIMER
    idle_seconds = _model_cache_idle_unload_seconds()
    now = time.monotonic() if now is None else float(now)
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE_LAST_USED_AT = now
        if _MODEL_CACHE_IDLE_TIMER is not None:
            _MODEL_CACHE_IDLE_TIMER.cancel()
            _MODEL_CACHE_IDLE_TIMER = None
        if idle_seconds <= 0:
            return
        timer = threading.Timer(idle_seconds, _clear_idle_model_cache_if_stale)
        timer.daemon = True
        _MODEL_CACHE_IDLE_TIMER = timer
        timer.start()


def _transcribe_with_cache_cleanup(request, *, backend=None):
    # The idle timer shares model ownership with inference and explicit unload.
    with _MODEL_EXECUTION_LOCK:
        with _MODEL_CACHE_LOCK:
            global _MODEL_CACHE_IDLE_TIMER
            if _MODEL_CACHE_IDLE_TIMER is not None:
                _MODEL_CACHE_IDLE_TIMER.cancel()
                _MODEL_CACHE_IDLE_TIMER = None
        return _transcribe_with_cache_cleanup_exclusive(request, backend=backend)


def _transcribe_with_cache_cleanup_exclusive(request, *, backend=None):
    try:
        _clear_stale_model_cache_before_request(request, backend=backend)
        return asr.transcribe_in_process(request, backend=backend)
    finally:
        if _clear_mlx_cache_after_request_enabled():
            _clear_mlx_cache()
        if backend is None:
            _schedule_model_cache_idle_unload()


def create_asr_http_server(
    *,
    host=DEFAULT_ASR_HOST,
    port=0,
    backend=None,
    scheduler=None,
):
    scheduler = scheduler or ASRRequestScheduler()
    registry = ASRRequestRegistry()
    runtime = capture_runtime_identity(Path(__file__).resolve().parent, product="asr")

    class ASRHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                self._send_json({"status": "ok", "request_deduplication": True, "request_cancellation": True,
                                 "runtime": runtime,
                                 "scheduler": scheduler.snapshot()})
                return
            if self.path == "/v1/model-state":
                self._send_json(_backend_model_state(backend=backend))
                return
            if urlsplit(self.path).path == "/v1/request-status":
                try:
                    values = parse_qs(urlsplit(self.path).query).get("request_id", [])
                    if len(values) != 1:
                        raise ValueError("A valid ASR request ID is required")
                    self._send_json({"status": registry.status(values[0])})
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return
            else:
                self._send_json({"error": "not found"}, status=404)
                return

        def do_POST(self):
            if self.path == "/v1/cancel":
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    if not 0 < length <= 1024:
                        raise ValueError("Invalid cancellation payload size")
                    payload = json.loads(self.rfile.read(length))
                    requested = registry.cancel(payload.get("request_id"))
                    self._send_json({"status": "requested" if requested else "completed"})
                except Exception as exc:
                    self._send_error(exc)
                return
            if self.path == "/v1/unload":
                try:
                    cleared, scheduler_timing = scheduler.submit_with_timing(
                        asr.ASR_PRIORITY_HIGH,
                        lambda: _unload_model_cache(backend=backend),
                        cancelled=self._client_disconnected,
                    )
                    self._send_json({
                        "status": "ok",
                        "cleared": bool(cleared),
                        "loaded_model_repo": _backend_model_state(backend=backend)["loaded_model_repo"],
                        "_server_timing": scheduler_timing,
                    })
                except Exception as exc:
                    self._send_error(exc)
                return
            if self.path != "/v1/transcribe":
                self._send_json({"error": "not found"}, status=404)
                return
            try:
                request_started = time.perf_counter()
                length = int(self.headers.get("Content-Length") or 0)
                raw_body = self.rfile.read(length)
                parse_started = time.perf_counter()
                content_type = str(self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if content_type == ASR_BINARY_CONTENT_TYPE:
                    request = request_from_binary_payload(raw_body)
                    transport_mode = "binary"
                else:
                    payload = json.loads(raw_body.decode("utf-8"))
                    request = request_from_payload(payload)
                    transport_mode = "json_base64"
                parse_seconds = time.perf_counter() - parse_started
                def transcribe_registered():
                    registry.mark_running(request.request_id)
                    return _transcribe_with_cache_cleanup(request, backend=backend)

                result, scheduler_timing = registry.execute(
                    request.request_id,
                    hashlib.sha256(raw_body).hexdigest(),
                    lambda: scheduler.submit_with_timing(
                        request.priority,
                        transcribe_registered,
                        cancelled=lambda: registry.cancellation_requested(request.request_id) or self._client_disconnected(),
                    ),
                )
                if isinstance(result, dict):
                    result.setdefault("_server_timing", {})
                    result["_server_timing"].update({
                        "transport_mode": transport_mode,
                        "request_parse_seconds": parse_seconds,
                        "request_bytes": len(raw_body),
                        "queue_wait_seconds": scheduler_timing["queue_wait_seconds"],
                        "processing_seconds": scheduler_timing["processing_seconds"],
                        "server_elapsed_seconds": time.perf_counter() - request_started,
                    })
                self._send_json(result_to_payload(result))
            except Exception as exc:
                self._send_error(exc)

        def _client_disconnected(self):
            try:
                readable, _writable, _errors = select.select([self.connection], [], [], 0)
                return bool(readable) and self.connection.recv(1, socket.MSG_PEEK) == b""
            except OSError:
                return True

        def _send_error(self, exc):
            status = 500
            if isinstance(exc, ASRQueueFullError):
                status = 503
            elif isinstance(exc, ASRQueueTimeoutError):
                status = 504
            elif isinstance(exc, ASRRequestCancelledError):
                status = 409
            self._send_json({"error": str(exc)}, status=status)

        def _send_json(self, payload, *, status=200):
            body = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def log_message(self, fmt, *args):
            return

    server = ThreadingHTTPServer((host, int(port)), ASRHandler)
    server.asr_scheduler = scheduler
    return server


def serve_forever(host=DEFAULT_ASR_HOST, port=DEFAULT_ASR_PORT):
    server = create_asr_http_server(host=host, port=port)
    try:
        server.serve_forever()
    finally:
        scheduler = getattr(server, "asr_scheduler", None)
        if scheduler is not None:
            scheduler.shutdown()


if __name__ == "__main__":
    serve_forever()
