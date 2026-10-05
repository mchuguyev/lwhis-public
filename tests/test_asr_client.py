import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from urllib import error

import numpy as np

from asr import TranscribeRequest
from asr_transport import (
    ASR_BINARY_CONTENT_TYPE,
    request_from_binary_payload,
    request_from_payload,
    result_to_payload,
)


class ASRClientTests(unittest.TestCase):
    def test_health_is_a_passive_get_and_accepts_legacy_metadata(self):
        from asr_client import ASRClient

        seen = []
        def handle(payload):
            seen.append(payload)
            return {"status": "ok"}

        with _fake_server(handle) as endpoint:
            client = ASRClient(endpoint)
            self.addCleanup(client.close)
            self.assertEqual(client.health(), {"status": "ok"})
        self.assertEqual(seen, [{"path": "/health"}])

    def test_health_rejects_malformed_response(self):
        from asr_client import ASRClient, ASRClientError

        with _fake_server(lambda payload: []) as endpoint:
            client = ASRClient(endpoint)
            self.addCleanup(client.close)
            with self.assertRaisesRegex(ASRClientError, "expected object"):
                client.health()

    def test_pending_cancellation_is_optional_on_legacy_servers(self):
        from asr_client import ASRClient
        with _fake_server(lambda payload: {"status": "requested"}) as endpoint:
            client = ASRClient(endpoint)
            self.addCleanup(client.close)
            self.assertTrue(client.cancel_request("request-id"))
        with _fake_server(lambda payload: {"error": "not found"}, status=404) as endpoint:
            client = ASRClient(endpoint)
            self.addCleanup(client.close)
            self.assertFalse(client.cancel_request("request-id"))

    def test_client_posts_transcribe_request_and_decodes_result(self):
        seen = []

        def handle(payload):
            request = request_from_payload(payload)
            seen.append(request)
            return result_to_payload({
                "text": "hello",
                "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
            })

        with _fake_server(handle) as endpoint:
            from asr_client import ASRClient

            result = ASRClient(endpoint, transport_mode="json_base64").transcribe(
                TranscribeRequest(
                    audio=np.array([0.1, 0.2], dtype=np.float32),
                    model_repo="repo",
                    sample_rate=16000,
                )
            )

        self.assertEqual(result["text"], "hello")
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].model_repo, "repo")
        self.assertEqual(seen[0].sample_rate, 16000)
        self.assertEqual(result["_transport"]["mode"], "json_base64")

    def test_client_can_use_binary_audio_transport(self):
        seen = []

        def handle(payload):
            self.assertEqual(payload["content_type"], ASR_BINARY_CONTENT_TYPE)
            request = request_from_binary_payload(payload["body"])
            seen.append(request)
            return result_to_payload({"text": "hello", "segments": []})

        with _fake_server(handle) as endpoint:
            from asr_client import ASRClient

            result = ASRClient(endpoint, transport_mode="binary").transcribe(
                TranscribeRequest(
                    audio=np.array([0.1, 0.2, -0.3], dtype=np.float32),
                    model_repo="repo",
                    sample_rate=16000,
                )
            )

        self.assertEqual(result["text"], "hello")
        self.assertEqual(result["_transport"]["mode"], "binary")
        np.testing.assert_array_equal(
            seen[0].audio,
            np.array([0.1, 0.2, -0.3], dtype=np.float32),
        )

    def test_client_raises_clear_error_on_http_failure(self):
        def handle(payload):
            return {"error": "bad"}

        with _fake_server(handle, status=500) as endpoint:
            from asr_client import ASRClient, ASRClientError

            with self.assertRaises(ASRClientError) as raised:
                ASRClient(endpoint).transcribe(
                    TranscribeRequest(audio="/tmp/audio.wav", model_repo="repo")
                )

        self.assertIn("HTTP 500", str(raised.exception))
        self.assertIn(": bad", str(raised.exception))
        self.assertFalse(raised.exception.safe_to_fallback)

    def test_http_error_detail_is_bounded_and_malformed_bodies_are_not_shown(self):
        from asr_client import ASRClient, ASRClientError
        request = TranscribeRequest(audio=[], model_repo="repo")
        bodies = (b"<html>proxy failure</html>", b"\xff", b"[]", b'{"error": {"secret": "value"}}')
        for body in bodies:
            client = ASRClient()
            with patch.object(client, "_post_bytes", return_value=(503, body)):
                with self.assertRaisesRegex(ASRClientError, "^ASR server HTTP 503$"):
                    client.transcribe(request)
        client = ASRClient()
        body = json.dumps({"error": "decoder\nfailed " + "x" * 1000}).encode()
        with patch.object(client, "_post_bytes", return_value=(500, body)):
            with self.assertRaises(ASRClientError) as raised:
                client.transcribe(request)
        self.assertNotIn("\n", str(raised.exception))
        self.assertLessEqual(len(str(raised.exception)), len("ASR server HTTP 500: ") + 500)

    def test_client_retries_transcribe_after_dropped_connection(self):
        from asr_client import ASRClient

        created = []

        class FakeResponse:
            status = 200
            will_close = False

            def read(self):
                return json.dumps(result_to_payload({
                    "text": "hello",
                    "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
                })).encode("utf-8")

        class FakeConnection:
            def __init__(self, fail_request):
                self.fail_request = fail_request
                self.closed = False

            def connect(self):
                pass

            def request(self, *args, **kwargs):
                if self.fail_request:
                    raise OSError("dropped")

            def getresponse(self):
                return FakeResponse()

            def close(self):
                self.closed = True

        def make_connection(*args, **kwargs):
            connection = FakeConnection(fail_request=len(created) == 0)
            created.append(connection)
            return connection

        with patch("asr_client.http_client.HTTPConnection", side_effect=make_connection), \
                patch.object(ASRClient, "_server_supports_request_deduplication", return_value=True):
            result = ASRClient("http://127.0.0.1:1").transcribe(
                TranscribeRequest(audio="/tmp/audio.wav", model_repo="repo")
            )

        self.assertEqual(result["text"], "hello")
        self.assertEqual(len(created), 2)
        self.assertTrue(created[0].closed)

    def test_lost_response_is_not_replayed_to_legacy_server(self):
        from asr_client import ASRClient, ASRClientError
        from unittest.mock import Mock
        from http.client import RemoteDisconnected

        connection = Mock()
        connection.getresponse.side_effect = RemoteDisconnected("lost response")
        client = ASRClient()
        with patch.object(client, "_new_connection", return_value=connection), \
                patch.object(client, "_server_supports_request_deduplication", return_value=False):
            with self.assertRaises(ASRClientError) as raised:
                client.transcribe(TranscribeRequest(audio=[], model_repo="repo"))
        connection.request.assert_called_once()
        self.assertFalse(raised.exception.safe_to_fallback)

    def test_retry_preserves_request_id_after_lost_response(self):
        from asr_client import ASRClient
        from unittest.mock import Mock
        from http.client import RemoteDisconnected

        first, second = Mock(), Mock()
        first.getresponse.side_effect = RemoteDisconnected("lost response")
        second.getresponse.return_value.status = 200
        second.getresponse.return_value.will_close = True
        second.getresponse.return_value.read.return_value = json.dumps(result_to_payload({"text": "hello"})).encode()
        client = ASRClient()
        with patch.object(client, "_new_connection", side_effect=[first, second]), \
                patch.object(client, "_server_supports_request_deduplication", return_value=True):
            client.transcribe(TranscribeRequest(audio=[], model_repo="repo"))
        self.assertEqual(first.request.call_args.kwargs["body"], second.request.call_args.kwargs["body"])
        self.assertTrue(request_from_binary_payload(first.request.call_args.kwargs["body"]).request_id)

    def test_refused_retry_cannot_fallback_after_an_accepted_request(self):
        from asr_client import ASRClient, ASRClientError
        from unittest.mock import Mock
        from http.client import RemoteDisconnected

        first, second = Mock(), Mock()
        first.getresponse.side_effect = RemoteDisconnected("lost response")
        second.connect.side_effect = ConnectionRefusedError("refused")
        client = ASRClient()
        with patch.object(client, "_new_connection", side_effect=[first, second]), \
                patch.object(client, "_server_supports_request_deduplication", return_value=True):
            with self.assertRaises(ASRClientError) as raised:
                client.transcribe(TranscribeRequest(audio=[], model_repo="repo"))
        self.assertFalse(raised.exception.safe_to_fallback)

    def test_client_closes_model_state_http_error_response(self):
        from asr_client import ASRClient, ASRClientError

        body = _CloseTrackingBody()
        http_error = error.HTTPError(
            "http://127.0.0.1:1/v1/model-state",
            500,
            "server error",
            {},
            body,
        )

        with patch("asr_client.request.urlopen", side_effect=http_error):
            with self.assertRaises(ASRClientError) as raised:
                ASRClient("http://127.0.0.1:1").model_state()

        self.assertIn("HTTP 500", str(raised.exception))
        self.assertTrue(body.closed_by_client)

    def test_client_reads_model_state(self):
        def handle(payload):
            self.assertEqual(payload["path"], "/v1/model-state")
            return {"loaded_model_repo": "repo-large"}

        with _fake_server(handle) as endpoint:
            from asr_client import ASRClient

            state = ASRClient(endpoint).model_state()

        self.assertEqual(state["loaded_model_repo"], "repo-large")


class _Handler(BaseHTTPRequestHandler):
    callback = None
    status = 200

    def do_GET(self):
        response = self.callback({"path": self.path})
        body = json.dumps(response).encode("utf-8")
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        content_type = str(self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if content_type == ASR_BINARY_CONTENT_TYPE:
            payload = {"content_type": content_type, "body": body}
        else:
            payload = json.loads(body.decode("utf-8"))
        response = self.callback(payload)
        body = json.dumps(response).encode("utf-8")
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


class _CloseTrackingBody:
    def __init__(self):
        self.closed_by_client = False

    def close(self):
        self.closed_by_client = True


class _fake_server:
    def __init__(self, callback, *, status=200):
        self.callback = callback
        self.status = status
        self.server = None
        self.thread = None

    def __enter__(self):
        class Handler(_Handler):
            pass

        Handler.callback = staticmethod(self.callback)
        Handler.status = self.status
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        return f"http://{host}:{port}"

    def __exit__(self, exc_type, exc, tb):
        self.server.shutdown()
        self.thread.join(timeout=1)
        self.server.server_close()


if __name__ == "__main__":
    unittest.main()
