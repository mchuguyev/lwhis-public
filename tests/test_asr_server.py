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
        self.loaded_repo = "repo-loaded"
        self.cleared = False

    def beam_search_available(self):
        return True

    def loaded_model_repo(self):
        return self.loaded_repo

    def clear_model_cache(self):
        self.cleared = True
        self.loaded_repo = None
        return True

    def transcribe(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        self.loaded_repo = kwargs.get("path_or_hf_repo")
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

    def test_model_state_endpoint_reports_loaded_backend_model(self):
        from asr_server import create_asr_http_server

        with _running_server(create_asr_http_server(backend=FakeBackend())) as endpoint:
            with request.urlopen(f"{endpoint}/v1/model-state", timeout=1) as response:
                payload = json.loads(response.read().decode("utf-8"))

        self.assertEqual(payload["loaded_model_repo"], "repo-loaded")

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
        self.assertEqual(result["_server_timing"]["transport_mode"], "binary")
        self.assertIn("queue_wait_seconds", result["_server_timing"])

    def test_transcribe_endpoint_accepts_binary_audio_transport(self):
        from asr_server import create_asr_http_server

        backend = FakeBackend()
        with _running_server(create_asr_http_server(backend=backend)) as endpoint:
            result = ASRClient(endpoint, transport_mode="binary").transcribe(
                TranscribeRequest(
                    audio=np.array([0.1, 0.2, -0.3], dtype=np.float32),
                    model_repo="repo",
                    sample_rate=16000,
                    language="en",
                    decode_mode="greedy",
                )
            )

        self.assertEqual(result["text"], "hello")
        self.assertEqual(result["_server_timing"]["transport_mode"], "binary")
        np.testing.assert_array_equal(
            backend.calls[0][0][0],
            np.array([0.1, 0.2, -0.3], dtype=np.float32),
        )

    def test_transcribe_endpoint_clears_mlx_cache_by_default(self):
        from asr_server import create_asr_http_server

        backend = FakeBackend()
        backend.loaded_repo = "repo"
        with patch.dict("os.environ", {}, clear=True), \
                patch("asr_server._clear_mlx_cache") as clear_cache:
            with _running_server(create_asr_http_server(backend=backend)) as endpoint:
                result = ASRClient(endpoint).transcribe(
                    TranscribeRequest(
                        audio=np.array([0.1, 0.2], dtype=np.float32),
                        model_repo="repo",
                    )
                )

        self.assertEqual(result["text"], "hello")
        clear_cache.assert_called_once()

    def test_transcribe_endpoint_can_skip_mlx_cache_clear_after_request(self):
        from asr_server import create_asr_http_server

        backend = FakeBackend()
        backend.loaded_repo = "repo"
        with patch.dict("os.environ", {"LWHIS_ASR_CLEAR_MLX_CACHE_AFTER_REQUEST": "0"}, clear=True), \
                patch("asr_server._clear_mlx_cache") as clear_cache:
            with _running_server(create_asr_http_server(backend=backend)) as endpoint:
                result = ASRClient(endpoint).transcribe(
                    TranscribeRequest(
                        audio=np.array([0.1, 0.2], dtype=np.float32),
                        model_repo="repo",
                    )
                )

        self.assertEqual(result["text"], "hello")
        clear_cache.assert_not_called()

    def test_default_model_cache_idle_unload_is_ten_minutes(self):
        import asr_server

        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(asr_server._model_cache_idle_unload_seconds(), 10 * 60.0)

    def test_transcribe_endpoint_clears_stale_backend_model_before_model_switch(self):
        from asr_server import create_asr_http_server

        backend = FakeBackend()
        backend.loaded_repo = "old-repo"
        with _running_server(create_asr_http_server(backend=backend)) as endpoint:
            result = ASRClient(endpoint).transcribe(
                TranscribeRequest(
                    audio=np.array([0.1, 0.2], dtype=np.float32),
                    model_repo="new-repo",
                )
            )

        self.assertEqual(result["text"], "hello")
        self.assertTrue(backend.cleared)
        self.assertEqual(backend.loaded_repo, "new-repo")

    def test_unload_endpoint_clears_backend_model(self):
        from asr_server import create_asr_http_server

        backend = FakeBackend()
        with _running_server(create_asr_http_server(backend=backend)) as endpoint:
            request_obj = request.Request(f"{endpoint}/v1/unload", method="POST")
            with request.urlopen(request_obj, timeout=1) as response:
                payload = json.loads(response.read().decode("utf-8"))

        self.assertEqual(payload["status"], "ok")
        self.assertTrue(payload["cleared"])
        self.assertIsNone(payload["loaded_model_repo"])
        self.assertTrue(backend.cleared)

    def test_idle_model_cache_clear_waits_until_idle_threshold(self):
        import asr_server

        with asr_server._MODEL_CACHE_LOCK:
            asr_server._MODEL_CACHE_LAST_USED_AT = 10.0
            asr_server._MODEL_CACHE_IDLE_TIMER = object()
        with patch.dict("os.environ", {"LWHIS_ASR_MODEL_IDLE_UNLOAD_SECONDS": "5"}), \
                patch("asr_server._clear_backend_model_cache", return_value=True) as clear:
            self.assertFalse(asr_server._clear_idle_model_cache_if_stale(now=14.9))
            self.assertTrue(asr_server._clear_idle_model_cache_if_stale(now=15.1))

        clear.assert_called_once()
        with asr_server._MODEL_CACHE_LOCK:
            self.assertIsNone(asr_server._MODEL_CACHE_IDLE_TIMER)

    def test_transcribe_cleanup_schedules_idle_unload_for_real_backend(self):
        import asr_server

        request_obj = TranscribeRequest(audio=np.array([0.1], dtype=np.float32), model_repo="repo")
        with patch("asr_server.asr.transcribe_in_process", return_value={"text": "ok"}), \
                patch("asr_server._clear_mlx_cache") as clear_cache, \
                patch("asr_server._schedule_model_cache_idle_unload") as schedule:
            result = asr_server._transcribe_with_cache_cleanup(request_obj, backend=None)

        self.assertEqual(result["text"], "ok")
        clear_cache.assert_called_once()
        schedule.assert_called_once()

    def test_transcribe_cleanup_can_skip_mlx_cache_clear_after_request(self):
        import asr_server

        request_obj = TranscribeRequest(audio=np.array([0.1], dtype=np.float32), model_repo="repo")
        with patch.dict("os.environ", {"LWHIS_ASR_CLEAR_MLX_CACHE_AFTER_REQUEST": "false"}), \
                patch("asr_server.asr.transcribe_in_process", return_value={"text": "ok"}), \
                patch("asr_server._clear_mlx_cache") as clear_cache, \
                patch("asr_server._schedule_model_cache_idle_unload") as schedule:
            result = asr_server._transcribe_with_cache_cleanup(request_obj, backend=None)

        self.assertEqual(result["text"], "ok")
        clear_cache.assert_not_called()
        schedule.assert_called_once()

    def test_transcribe_cleanup_skips_idle_unload_for_injected_backend(self):
        import asr_server

        request_obj = TranscribeRequest(audio=np.array([0.1], dtype=np.float32), model_repo="repo")
        with patch("asr_server.asr.transcribe_in_process", return_value={"text": "ok"}), \
                patch("asr_server._clear_mlx_cache"), \
                patch("asr_server._schedule_model_cache_idle_unload") as schedule:
            asr_server._transcribe_with_cache_cleanup(request_obj, backend=FakeBackend())

        schedule.assert_not_called()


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
