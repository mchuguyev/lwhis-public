"""HTTP client for the local ASR server."""

from __future__ import annotations

import json
from urllib import error, request

from asr_transport import request_to_payload, result_from_payload


DEFAULT_ASR_SERVER_URL = "http://127.0.0.1:17654"
DEFAULT_ASR_REQUEST_TIMEOUT_SECONDS = 900.0


class ASRClientError(RuntimeError):
    pass


class ASRClient:
    def __init__(self, endpoint=DEFAULT_ASR_SERVER_URL, *, timeout=DEFAULT_ASR_REQUEST_TIMEOUT_SECONDS):
        self.endpoint = str(endpoint).rstrip("/")
        self.timeout = float(timeout)

    def transcribe(self, transcribe_request):
        payload = json.dumps(request_to_payload(transcribe_request)).encode("utf-8")
        http_request = request.Request(
            f"{self.endpoint}/v1/transcribe",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(http_request, timeout=self.timeout) as response:
                status = int(getattr(response, "status", 200))
                body = response.read().decode("utf-8")
        except error.HTTPError as exc:
            exc.close()
            raise ASRClientError(f"ASR server HTTP {exc.code}") from exc
        except OSError as exc:
            raise ASRClientError(f"ASR server unavailable: {exc}") from exc

        if status < 200 or status >= 300:
            raise ASRClientError(f"ASR server HTTP {status}")
        try:
            return result_from_payload(json.loads(body))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ASRClientError(f"Invalid ASR server response: {exc}") from exc

    def model_state(self):
        try:
            with request.urlopen(f"{self.endpoint}/v1/model-state", timeout=min(self.timeout, 1.0)) as response:
                status = int(getattr(response, "status", 200))
                body = response.read().decode("utf-8")
        except error.HTTPError as exc:
            exc.close()
            raise ASRClientError(f"ASR server HTTP {exc.code}") from exc
        except OSError as exc:
            raise ASRClientError(f"ASR server unavailable: {exc}") from exc

        if status < 200 or status >= 300:
            raise ASRClientError(f"ASR server HTTP {status}")
        try:
            payload = json.loads(body)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ASRClientError(f"Invalid ASR server response: {exc}") from exc
        if not isinstance(payload, dict):
            raise ASRClientError("Invalid ASR server response: expected object")
        return payload
