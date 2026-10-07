import json
import http.client
import time
import threading
import unittest
from unittest.mock import patch
from urllib import request

import numpy as np

from asr import TranscribeRequest
from asr_client import ASRClient, ASRClientError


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
    def test_health_reports_frozen_startup_identity_without_inference(self):
        import asr_server

        backend = FakeBackend()
        with patch.object(asr_server, "capture_runtime_identity", return_value={"build_id": "at-startup"}) as capture:
            server = asr_server.create_asr_http_server(backend=backend)
            with _running_server(server) as endpoint:
                client = ASRClient(endpoint)
                self.addCleanup(client.close)
                for _ in range(2):
                    self.assertEqual(client.health()["runtime"]["build_id"], "at-startup")
            capture.assert_called_once()
        self.assertEqual(backend.calls, [])

    def test_request_status_tracks_queue_and_decode_without_waiting_for_backend(self):
        from asr_scheduler import ASRRequestScheduler
        from asr_server import create_asr_http_server
        from dictation_queue_status import request_status

        scheduler = ASRRequestScheduler()
        release_queue, worker = self._block_scheduler(scheduler)
        entered, release_decode = threading.Event(), threading.Event()
        backend = FakeBackend()
        original = backend.transcribe

        def decode(*args, **kwargs):
            entered.set()
            release_decode.wait(3)
            return original(*args, **kwargs)

        backend.transcribe = decode
        result = []
        with _running_server(create_asr_http_server(backend=backend, scheduler=scheduler)) as endpoint:
            client = ASRClient(endpoint)
            self.addCleanup(client.close)
            request_id = "status-test"
            self.assertEqual(request_status(request_id, endpoint=endpoint), "unknown")
            transcribe = threading.Thread(target=lambda: result.append(client.transcribe(
                TranscribeRequest(audio=[0.1], model_repo="repo", request_id=request_id)
            )))
            transcribe.start()
            try:
                self._wait_pending(scheduler, 1)
                self.assertEqual(request_status(request_id, endpoint=endpoint), "queued")
                release_queue.set()
                worker.join(1)
                self.assertTrue(entered.wait(1))
                self.assertEqual(request_status(request_id, endpoint=endpoint), "running")
            finally:
                release_queue.set()
                release_decode.set()
                transcribe.join(2)
            self.assertFalse(transcribe.is_alive())
            self.assertEqual(request_status(request_id, endpoint=endpoint), "completed")
            self.assertEqual(result[0]["text"], "hello")

    def _block_scheduler(self, scheduler):
        entered, release = threading.Event(), threading.Event()

        def block():
            entered.set()
            release.wait(3)

        worker = threading.Thread(target=lambda: scheduler.submit("bulk", block))
        worker.start()
        self.assertTrue(entered.wait(1))
        self.addCleanup(worker.join, 1)
        self.addCleanup(scheduler.shutdown)
        self.addCleanup(release.set)
        return release, worker

    def _wait_pending(self, scheduler, count):
        deadline = time.monotonic() + 1
        while scheduler.snapshot()["pending"] != count and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(scheduler.snapshot()["pending"], count)

    def test_queued_http_request_times_out_without_backend_or_retry(self):
        from asr_scheduler import ASRRequestScheduler
        from asr_server import create_asr_http_server

        scheduler = ASRRequestScheduler(queue_wait_seconds=0.1)
        release, worker = self._block_scheduler(scheduler)
        backend = FakeBackend()
        request_obj = TranscribeRequest(audio=np.array([0.1], dtype=np.float32),
                                        model_repo="repo", request_id="queue-timeout")
        with _running_server(create_asr_http_server(backend=backend, scheduler=scheduler)) as endpoint:
            client = ASRClient(endpoint)
            self.addCleanup(client.close)
            for _ in range(2):
                with self.assertRaisesRegex(ASRClientError, "HTTP 504") as caught:
                    client.transcribe(request_obj)
                self.assertFalse(caught.exception.safe_to_fallback)
            self.assertEqual(scheduler.snapshot()["pending"], 0)
            release.set()
            worker.join(1)
        self.assertEqual(backend.calls, [])

    def test_disconnected_waiting_http_request_is_cancelled(self):
        from asr_scheduler import ASRRequestScheduler
        from asr_server import create_asr_http_server
        from asr_transport import request_to_payload

        scheduler = ASRRequestScheduler()
        release, worker = self._block_scheduler(scheduler)
        backend = FakeBackend()
        with _running_server(create_asr_http_server(backend=backend, scheduler=scheduler)) as endpoint:
            connection = http.client.HTTPConnection(endpoint.removeprefix("http://"), timeout=1)
            self.addCleanup(connection.close)
            body = json.dumps(request_to_payload(TranscribeRequest(audio=[0.1], model_repo="repo")))
            connection.request("POST", "/v1/transcribe", body, {"Content-Type": "application/json"})
            self._wait_pending(scheduler, 1)
            connection.close()
            self._wait_pending(scheduler, 0)
            release.set()
            worker.join(1)
        self.assertEqual(backend.calls, [])

    def test_explicit_cancel_removes_pending_http_request_without_inference(self):
        from asr_scheduler import ASRRequestScheduler
        from asr_server import create_asr_http_server
        scheduler = ASRRequestScheduler()
        release, worker = self._block_scheduler(scheduler)
        backend = FakeBackend()
        failures = []
        with _running_server(create_asr_http_server(backend=backend, scheduler=scheduler)) as endpoint:
            client, canceller = ASRClient(endpoint), ASRClient(endpoint)
            self.addCleanup(client.close)
            self.addCleanup(canceller.close)
            def transcribe():
                try:
                    client.transcribe(TranscribeRequest(audio=[0.1], model_repo="repo", request_id="cancel-me"))
                except ASRClientError as exc:
                    failures.append(str(exc))
            pending = threading.Thread(target=transcribe)
            pending.start()
            try:
                self._wait_pending(scheduler, 1)
                self.assertTrue(canceller.cancel_request("cancel-me"))
                pending.join(1)
                self.assertFalse(pending.is_alive())
                self.assertEqual(scheduler.snapshot()["pending"], 0)
                self.assertIn("HTTP 409", failures[0])
            finally:
                release.set()
                worker.join(1)
                pending.join(1)
        self.assertEqual(backend.calls, [])

    def test_cancellation_before_submission_and_after_inference_start_are_safe(self):
        from asr_server import create_asr_http_server
        backend = FakeBackend()
        with _running_server(create_asr_http_server(backend=backend)) as endpoint:
            client = ASRClient(endpoint)
            self.addCleanup(client.close)
            self.assertTrue(client.cancel_request("cancel-before"))
            with self.assertRaisesRegex(ASRClientError, "HTTP 409"):
                client.transcribe(TranscribeRequest(audio=[0.1], model_repo="repo", request_id="cancel-before"))
        self.assertEqual(backend.calls, [])
        entered, release = threading.Event(), threading.Event()
        original = backend.transcribe
        def decode(*args, **kwargs):
            entered.set()
            release.wait(2)
            return original(*args, **kwargs)
        backend.transcribe = decode
        results = []
        with _running_server(create_asr_http_server(backend=backend)) as endpoint:
            client, canceller = ASRClient(endpoint), ASRClient(endpoint)
            self.addCleanup(client.close)
            self.addCleanup(canceller.close)
            thread = threading.Thread(target=lambda: results.append(client.transcribe(
                TranscribeRequest(audio=[0.1], model_repo="repo", request_id="running"))))
            thread.start()
            try:
                self.assertTrue(entered.wait(1))
                self.assertTrue(canceller.cancel_request("running"))
            finally:
                release.set()
                thread.join(1)
            self.assertFalse(thread.is_alive())
        self.assertEqual(results[0]["text"], "hello")
        self.assertEqual(len(backend.calls), 1)

    def test_full_queue_returns_busy_without_backend(self):
        from asr_scheduler import ASRRequestScheduler
        from asr_server import create_asr_http_server

        scheduler = ASRRequestScheduler(max_pending=1)
        release, active = self._block_scheduler(scheduler)
        pending = threading.Thread(target=lambda: scheduler.submit("bulk", lambda: None))
        pending.start()
        self._wait_pending(scheduler, 1)
        backend = FakeBackend()
        try:
            with _running_server(create_asr_http_server(backend=backend, scheduler=scheduler)) as endpoint:
                client = ASRClient(endpoint)
                self.addCleanup(client.close)
                with self.assertRaisesRegex(ASRClientError, "HTTP 503"):
                    client.transcribe(TranscribeRequest(audio=[0.1], model_repo="repo", priority="high"))
                release.set()
                active.join(1)
                pending.join(1)
        finally:
            release.set()
            pending.join(1)
        self.assertEqual(backend.calls, [])

    def test_idle_unload_waits_for_inference_and_rechecks_last_use(self):
        import asr_server

        entered, release = threading.Event(), threading.Event()
        unload_finished = threading.Event()
        outcomes = []

        def decode(*args, **kwargs):
            entered.set()
            release.wait(2)
            return {"text": "hello"}

        def mark_completed():
            with asr_server._MODEL_CACHE_LOCK:
                asr_server._MODEL_CACHE_LAST_USED_AT = 15.1

        def idle_unload():
            outcomes.append(asr_server._clear_idle_model_cache_if_stale(now=15.1))
            unload_finished.set()

        request_obj = TranscribeRequest(audio=[], model_repo="repo")
        with patch.dict("os.environ", {"LWHIS_ASR_MODEL_IDLE_UNLOAD_SECONDS": "5"}), \
                patch("asr_server._MODEL_CACHE_LAST_USED_AT", 10.0), \
                patch("asr_server._MODEL_CACHE_IDLE_TIMER", None), \
                patch("asr_server.asr.transcribe_in_process", side_effect=decode), \
                patch("asr_server._clear_stale_model_cache_before_request"), \
                patch("asr_server._clear_mlx_cache"), \
                patch("asr_server._schedule_model_cache_idle_unload", side_effect=mark_completed), \
                patch("asr_server._clear_backend_model_cache") as clear:
            inference = threading.Thread(target=lambda: asr_server._transcribe_with_cache_cleanup(request_obj))
            inference.start()
            self.assertTrue(entered.wait(1))
            timer = threading.Thread(target=idle_unload)
            timer.start()
            try:
                self.assertFalse(unload_finished.wait(0.05))
                clear.assert_not_called()
            finally:
                release.set()
                inference.join(2)
                timer.join(2)
            self.assertEqual(outcomes, [False])
            clear.assert_not_called()

    def test_new_inference_cancels_pending_idle_timer(self):
        import asr_server
        from unittest.mock import Mock

        timer = Mock()
        with patch("asr_server._MODEL_CACHE_IDLE_TIMER", timer), \
                patch("asr_server._clear_stale_model_cache_before_request"), \
                patch("asr_server.asr.transcribe_in_process", return_value={}), \
                patch("asr_server._clear_mlx_cache"), \
                patch("asr_server._schedule_model_cache_idle_unload"):
            asr_server._transcribe_with_cache_cleanup(TranscribeRequest(audio=[], model_repo="repo"))
        timer.cancel.assert_called_once()

    def test_duplicate_transcribe_requests_run_backend_once(self):
        from asr_server import create_asr_http_server

        backend = FakeBackend()
        request_obj = TranscribeRequest(audio=np.array([0.1], dtype=np.float32),
                                        model_repo="repo", request_id="retry-test")
        with _running_server(create_asr_http_server(backend=backend)) as endpoint:
            client = ASRClient(endpoint)
            first = client.transcribe(request_obj)
            second = client.transcribe(request_obj)
            client.close()
        self.assertEqual(first["text"], second["text"])
        self.assertEqual(len(backend.calls), 1)

    def test_health_endpoint(self):
        from asr_server import create_asr_http_server

        with _running_server(create_asr_http_server(backend=FakeBackend())) as endpoint:
            with request.urlopen(f"{endpoint}/health", timeout=1) as response:
                payload = json.loads(response.read().decode("utf-8"))

        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["scheduler"]["pending"], 0)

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
