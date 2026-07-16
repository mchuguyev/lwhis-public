import json
import threading
import unittest
from unittest.mock import patch
from urllib import request

import numpy as np

from asr import TranscribeRequest
from asr_client import ASRClient


class FakeBackend:
    def __init__(self):
        self.calls = []

    def beam_search_available(self):
        return True

    def transcribe(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return {
            "text": "hello",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
        }


class ASRServerTests(unittest.TestCase):
    def test_health_endpoint(self):
        from asr_server import create_asr_http_server

        with _running_server(create_asr_http_server(backend=FakeBackend())) as endpoint:
            with request.urlopen(f"{endpoint}/health", timeout=1) as response:
                payload = json.loads(response.read().decode("utf-8"))

        self.assertEqual(payload["status"], "ok")

    def test_transcribe_endpoint_uses_injected_backend(self):
        from asr_server import create_asr_http_server

        backend = FakeBackend()
        with _running_server(create_asr_http_server(backend=backend)) as endpoint:
            result = ASRClient(endpoint).transcribe(
                TranscribeRequest(
                    audio=np.array([0.1, 0.2], dtype=np.float32),
                    model_repo="repo",
                    sample_rate=16000,
                    language="en",
                    decode_mode="beam-3",
                )
            )

        self.assertEqual(result["text"], "hello")
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(backend.calls[0][1]["path_or_hf_repo"], "repo")
        self.assertEqual(backend.calls[0][1]["language"], "en")
        self.assertEqual(backend.calls[0][1]["beam_size"], 3)

    def test_transcribe_endpoint_clears_mlx_cache_after_request(self):
        from asr_server import create_asr_http_server

        backend = FakeBackend()
        with patch("asr_server._clear_mlx_cache") as clear_cache:
            with _running_server(create_asr_http_server(backend=backend)) as endpoint:
                result = ASRClient(endpoint).transcribe(
                    TranscribeRequest(
                        audio=np.array([0.1, 0.2], dtype=np.float32),
                        model_repo="repo",
                    )
                )

        self.assertEqual(result["text"], "hello")
        clear_cache.assert_called_once()


class _running_server:
    def __init__(self, server):
        self.server = server
        self.thread = None

    def __enter__(self):
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        return f"http://{host}:{port}"

    def __exit__(self, exc_type, exc, tb):
        self.server.shutdown()
        self.thread.join(timeout=1)
        scheduler = getattr(self.server, "asr_scheduler", None)
        if scheduler is not None:
            scheduler.shutdown()
        self.server.server_close()


if __name__ == "__main__":
    unittest.main()
