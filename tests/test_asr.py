import unittest
import threading
from unittest.mock import Mock

from live_decode import LIVE_DECODE_BEAM_3, LIVE_DECODE_GREEDY


class FakeBackend:
    def __init__(self, *, beam_available=True):
        self.beam_available = beam_available
        self.calls = []

    def beam_search_available(self):
        return self.beam_available

    def transcribe(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return {
            "text": "hello",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
        }

    def loaded_model_repo(self):
        return "repo-loaded"


class ASRContractTests(unittest.TestCase):
    def test_fallback_serializes_inference_and_releases_lock_after_errors(self):
        from asr import TranscribeRequest, transcribe

        entered, release, second_entered = threading.Event(), threading.Event(), threading.Event()
        errors = []

        def decode(audio, **kwargs):
            if kwargs["path_or_hf_repo"] == "first":
                entered.set()
                release.wait(2)
                raise ValueError("decode failed")
            second_entered.set()
            return {"text": "ok"}

        backend = FakeBackend()
        backend.transcribe = Mock(side_effect=decode)

        def run(model):
            try:
                transcribe(TranscribeRequest(audio=[], model_repo=model), backend=backend,
                           use_server=True, ensure_server_running=lambda: False)
            except ValueError as exc:
                errors.append(str(exc))

        first = threading.Thread(target=run, args=("first",))
        second = threading.Thread(target=run, args=("second",))
        first.start()
        try:
            self.assertTrue(entered.wait(1))
            second.start()
            self.assertFalse(second_entered.wait(0.1))
        finally:
            release.set()
            first.join(2)
            if second.ident is not None:
                second.join(2)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertTrue(second_entered.is_set())
        self.assertEqual(errors, ["decode failed"])

    def test_transcribe_maps_request_to_backend_kwargs(self):
        from asr import TranscribeRequest, transcribe

        backend = FakeBackend()
        audio = object()
        request = TranscribeRequest(
            audio=audio,
            model_repo="repo",
            sample_rate=16000,
            language="en",
            decode_mode=LIVE_DECODE_BEAM_3,
            initial_prompt="Use Anthropic.",
            options={
                "temperature": 0.0,
                "condition_on_previous_text": False,
            },
        )

        result = transcribe(request, backend=backend)

        self.assertEqual(result["text"], "hello")
        self.assertEqual(backend.calls, [(
            (audio,),
            {
                "path_or_hf_repo": "repo",
                "language": "en",
                "initial_prompt": "Use Anthropic.",
                "temperature": 0.0,
                "condition_on_previous_text": False,
                "beam_size": 3,
            },
        )])

    def test_priority_and_sample_rate_are_metadata_not_mlx_kwargs(self):
        from asr import TranscribeRequest, transcribe

        backend = FakeBackend()
        request = TranscribeRequest(
            audio="audio.wav",
            model_repo="repo",
            sample_rate=48000,
            priority="high",
            request_id="dictation-1",
        )

        transcribe(request, backend=backend)

        self.assertEqual(request.priority, "high")
        self.assertEqual(request.sample_rate, 48000)
        self.assertEqual(request.request_id, "dictation-1")
        _, kwargs = backend.calls[0]
        self.assertNotIn("priority", kwargs)
        self.assertNotIn("sample_rate", kwargs)
        self.assertNotIn("request_id", kwargs)

    def test_default_priority_is_bulk(self):
        from asr import TranscribeRequest

        request = TranscribeRequest(audio=[], model_repo="repo")

        self.assertEqual(request.priority, "bulk")

    def test_greedy_decode_does_not_add_beam_size(self):
        from asr import TranscribeRequest, transcribe

        backend = FakeBackend()
        request = TranscribeRequest(
            audio=[],
            model_repo="repo",
            decode_mode=LIVE_DECODE_GREEDY,
        )

        transcribe(request, backend=backend)

        _, kwargs = backend.calls[0]
        self.assertNotIn("beam_size", kwargs)

    def test_unavailable_beam_falls_back_to_greedy_kwargs(self):
        from asr import TranscribeRequest, transcribe

        backend = FakeBackend(beam_available=False)
        request = TranscribeRequest(
            audio=[],
            model_repo="repo",
            decode_mode=LIVE_DECODE_BEAM_3,
        )

        transcribe(request, backend=backend)

        _, kwargs = backend.calls[0]
        self.assertNotIn("beam_size", kwargs)

    def test_backend_capabilities_are_exposed_without_importing_backend_in_callers(self):
        from asr import backend_info, beam_search_available

        class BackendWithInfo(FakeBackend):
            def backend_info(self):
                return {"name": "fake", "beam_search_available": self.beam_available}

        self.assertTrue(beam_search_available(backend=BackendWithInfo()))
        self.assertFalse(beam_search_available(backend=BackendWithInfo(beam_available=False)))
        self.assertEqual(
            backend_info(backend=BackendWithInfo(beam_available=False)),
            {"name": "fake", "beam_search_available": False},
        )

    def test_loaded_model_repo_uses_injected_backend_when_not_in_server_mode(self):
        from asr import loaded_model_repo

        self.assertEqual(loaded_model_repo(backend=FakeBackend(), use_server=False), "repo-loaded")

    def test_loaded_model_repo_reads_server_client_state(self):
        from asr import loaded_model_repo

        class Client:
            def model_state(self):
                return {"loaded_model_repo": "repo-server"}

        self.assertEqual(loaded_model_repo(client=Client()), "repo-server")

    def test_transcribe_uses_server_client_when_no_backend_is_injected(self):
        from asr import TranscribeRequest, last_transcribe_route, transcribe

        class Client:
            def __init__(self):
                self.calls = []

            def transcribe(self, request):
                self.calls.append(request)
                return {"text": "from server"}

        client = Client()
        request = TranscribeRequest(audio=[], model_repo="repo")

        result = transcribe(
            request,
            client=client,
            ensure_server_running=lambda: True,
        )

        self.assertEqual(result["text"], "from server")
        self.assertEqual(client.calls, [request])
        self.assertEqual(last_transcribe_route(), "server")

    def test_transcribe_falls_back_only_when_request_was_not_sent(self):
        from asr import TranscribeRequest, last_transcribe_route, transcribe
        from asr_client import ASRClientError

        class Client:
            def transcribe(self, request):
                raise ASRClientError("connection refused", safe_to_fallback=True)

        backend = FakeBackend()
        result = transcribe(
            TranscribeRequest(audio=[], model_repo="repo"),
            client=Client(),
            backend=backend,
            use_server=True,
            ensure_server_running=lambda: True,
        )

        self.assertEqual(result["text"], "hello")
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(last_transcribe_route(), "in_process_fallback")

    def test_ambiguous_server_error_never_starts_local_inference(self):
        from asr import TranscribeRequest, last_transcribe_route, transcribe
        from asr_client import ASRClientError

        class Client:
            def transcribe(self, request):
                raise ASRClientError("response lost")

        backend = FakeBackend()
        with self.assertRaises(ASRClientError):
            transcribe(TranscribeRequest(audio=[], model_repo="repo"),
                       client=Client(), backend=backend, use_server=True,
                       ensure_server_running=lambda: True)
        self.assertEqual(backend.calls, [])
        self.assertEqual(last_transcribe_route(), "server_error")

    def test_injected_backend_can_bypass_server_mode(self):
        from asr import TranscribeRequest, last_transcribe_route, transcribe

        class Client:
            def transcribe(self, request):
                raise AssertionError("client should not be used")

        backend = FakeBackend()
        result = transcribe(
            TranscribeRequest(audio=[], model_repo="repo"),
            client=Client(),
            backend=backend,
            use_server=False,
        )

        self.assertEqual(result["text"], "hello")
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(last_transcribe_route(), "in_process")

    def test_unhealthy_server_records_in_process_fallback_route(self):
        from asr import TranscribeRequest, last_transcribe_route, transcribe

        backend = FakeBackend()

        result = transcribe(
            TranscribeRequest(audio=[], model_repo="repo"),
            backend=backend,
            use_server=True,
            ensure_server_running=lambda: False,
        )

        self.assertEqual(result["text"], "hello")
        self.assertEqual(last_transcribe_route(), "in_process_fallback")


if __name__ == "__main__":
    unittest.main()
