"""Loopback HTTP ASR server."""

from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from asr_server_process import configure_asr_tracker_executable

configure_asr_tracker_executable()

import asr
from asr_scheduler import ASRRequestScheduler
from asr_transport import request_from_payload, result_to_payload


DEFAULT_ASR_HOST = "127.0.0.1"
DEFAULT_ASR_PORT = 17654
DEFAULT_MODEL_CACHE_IDLE_UNLOAD_SECONDS = 30 * 60.0
_MODEL_CACHE_LOCK = threading.Lock()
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


def _clear_backend_model_cache():
    try:
        import whisper_backend
    except Exception:
        _clear_mlx_cache()
        return False
    try:
        cleared = bool(whisper_backend.clear_model_cache())
    except Exception:
        cleared = False
    _clear_mlx_cache()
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
    try:
        return asr.transcribe_in_process(request, backend=backend)
    finally:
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

    class ASRHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                self._send_json({"status": "ok"})
                return
            if self.path == "/v1/model-state":
                self._send_json(_backend_model_state(backend=backend))
                return
            else:
                self._send_json({"error": "not found"}, status=404)
                return

        def do_POST(self):
            if self.path != "/v1/transcribe":
                self._send_json({"error": "not found"}, status=404)
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                request = request_from_payload(payload)
                result = scheduler.submit(
                    request.priority,
                    lambda: _transcribe_with_cache_cleanup(request, backend=backend),
                )
                self._send_json(result_to_payload(result))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)

        def _send_json(self, payload, *, status=200):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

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
