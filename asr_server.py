"""Loopback HTTP ASR server."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from asr_server_process import configure_asr_tracker_executable

configure_asr_tracker_executable()

import asr
from asr_scheduler import ASRRequestScheduler
from asr_transport import request_from_payload, result_to_payload


DEFAULT_ASR_HOST = "127.0.0.1"
DEFAULT_ASR_PORT = 17654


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


def _transcribe_with_cache_cleanup(request, *, backend=None):
    try:
        return asr.transcribe_in_process(request, backend=backend)
    finally:
        _clear_mlx_cache()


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
            if self.path != "/health":
                self._send_json({"error": "not found"}, status=404)
                return
            self._send_json({"status": "ok"})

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
