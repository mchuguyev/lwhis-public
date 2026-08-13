"""HTTP client for the local ASR server."""

from __future__ import annotations

import json
import os
import time
from urllib import error, request

from asr_transport import (
    ASR_BINARY_CONTENT_TYPE,
    ASR_JSON_CONTENT_TYPE,
    ASR_TRANSPORT_BINARY,
    normalize_asr_transport_mode,
    request_to_binary_payload,
    request_to_payload,
    result_from_payload,
)


DEFAULT_ASR_SERVER_URL = "http://127.0.0.1:17654"
DEFAULT_ASR_REQUEST_TIMEOUT_SECONDS = 900.0


class ASRClientError(RuntimeError):
    pass


class ASRClient:
    def __init__(
        self,
        endpoint=DEFAULT_ASR_SERVER_URL,
        *,
        timeout=DEFAULT_ASR_REQUEST_TIMEOUT_SECONDS,
        transport_mode=None,
    ):
        self.endpoint = str(endpoint).rstrip("/")
        self.timeout = float(timeout)
        self.transport_mode = normalize_asr_transport_mode(
            transport_mode or os.environ.get("LWHIS_ASR_TRANSPORT")
        )

    def transcribe(self, transcribe_request):
        encode_started = time.perf_counter()
        if self.transport_mode == ASR_TRANSPORT_BINARY:
            payload = request_to_binary_payload(transcribe_request)
            content_type = ASR_BINARY_CONTENT_TYPE
        else:
            payload = json.dumps(request_to_payload(transcribe_request)).encode("utf-8")
            content_type = ASR_JSON_CONTENT_TYPE
        encode_seconds = time.perf_counter() - encode_started
        http_request = request.Request(
            f"{self.endpoint}/v1/transcribe",
            data=payload,
            headers={"Content-Type": content_type},
            method="POST",
        )
        request_started = time.perf_counter()
        try:
            with request.urlopen(http_request, timeout=self.timeout) as response:
                status = int(getattr(response, "status", 200))
                body_bytes = response.read()
        except error.HTTPError as exc:
            exc.close()
            raise ASRClientError(f"ASR server HTTP {exc.code}") from exc
        except OSError as exc:
            raise ASRClientError(f"ASR server unavailable: {exc}") from exc
        request_seconds = time.perf_counter() - request_started

        if status < 200 or status >= 300:
            raise ASRClientError(f"ASR server HTTP {status}")
        decode_started = time.perf_counter()
        try:
            result = result_from_payload(json.loads(body_bytes.decode("utf-8")))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ASRClientError(f"Invalid ASR server response: {exc}") from exc
        decode_seconds = time.perf_counter() - decode_started
        if isinstance(result, dict):
            result.setdefault("_transport", {})
            result["_transport"].update({
                "mode": self.transport_mode,
                "request_encode_seconds": encode_seconds,
                "request_roundtrip_seconds": request_seconds,
                "response_decode_seconds": decode_seconds,
                "request_bytes": len(payload),
                "response_bytes": len(body_bytes),
            })
        return result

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
