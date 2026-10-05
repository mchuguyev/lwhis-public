"""HTTP client for the local ASR server."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import replace
from http import client as http_client
from urllib import error, parse, request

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
    def __init__(self, message, *, safe_to_fallback=False):
        super().__init__(message)
        self.safe_to_fallback = bool(safe_to_fallback)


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
        parsed = parse.urlsplit(self.endpoint)
        self._scheme = (parsed.scheme or "http").lower()
        self._netloc = parsed.netloc
        self._base_path = parsed.path.rstrip("/")
        self._connection = None

    def close(self):
        connection = self._connection
        self._connection = None
        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass

    def transcribe(self, transcribe_request):
        if not transcribe_request.request_id:
            transcribe_request = replace(transcribe_request, request_id=uuid.uuid4().hex)
        encode_started = time.perf_counter()
        if self.transport_mode == ASR_TRANSPORT_BINARY:
            payload = request_to_binary_payload(transcribe_request)
            content_type = ASR_BINARY_CONTENT_TYPE
        else:
            payload = json.dumps(request_to_payload(transcribe_request)).encode("utf-8")
            content_type = ASR_JSON_CONTENT_TYPE
        encode_seconds = time.perf_counter() - encode_started
        request_started = time.perf_counter()
        try:
            status, body_bytes = self._post_bytes(
                "/v1/transcribe",
                payload,
                {"Content-Type": content_type},
            )
        except ASRClientError:
            self.close()
            raise
        request_seconds = time.perf_counter() - request_started

        if status < 200 or status >= 300:
            detail = ""
            try:
                failure = json.loads(body_bytes.decode("utf-8"))
                if isinstance(failure, dict) and isinstance(failure.get("error"), str):
                    detail = " ".join(failure["error"].split())[:500]
            except (UnicodeError, ValueError):
                pass
            suffix = f": {detail}" if detail else ""
            raise ASRClientError(f"ASR server HTTP {status}{suffix}")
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

    def cancel_request(self, request_id):
        payload = json.dumps({"request_id": request_id}).encode("utf-8")
        status, body = self._post_bytes("/v1/cancel", payload, {"Content-Type": ASR_JSON_CONTENT_TYPE})
        if status == 404:
            return False
        if status != 200:
            raise ASRClientError(f"ASR cancellation HTTP {status}")
        try:
            result = json.loads(body)
            return isinstance(result, dict) and result.get("status") in {"requested", "completed"}
        except (UnicodeError, ValueError) as exc:
            raise ASRClientError("Invalid ASR cancellation response") from exc

    def _request_path(self, path):
        if not self._base_path:
            return path
        return f"{self._base_path}{path}"

    def _new_connection(self):
        if not self._netloc:
            raise OSError(f"invalid ASR endpoint: {self.endpoint}")
        if self._scheme == "https":
            return http_client.HTTPSConnection(self._netloc, timeout=self.timeout)
        if self._scheme != "http":
            raise OSError(f"unsupported ASR endpoint scheme: {self._scheme}")
        return http_client.HTTPConnection(self._netloc, timeout=self.timeout)

    def _post_bytes(self, path, payload, headers):
        last_error = None
        safe_to_fallback = False
        may_have_been_submitted = False
        for attempt in range(2):
            connection = self._connection
            if connection is None:
                try:
                    connection = self._new_connection()
                    connection.connect()
                except (OSError, http_client.HTTPException) as exc:
                    last_error = exc
                    safe_to_fallback = not may_have_been_submitted
                    if connection is not None:
                        connection.close()
                    continue
                self._connection = connection
            try:
                may_have_been_submitted = True
                connection.request(
                    "POST",
                    self._request_path(path),
                    body=payload,
                    headers=headers,
                )
                response = connection.getresponse()
                try:
                    status = int(response.status)
                    body_bytes = response.read()
                finally:
                    if getattr(response, "will_close", False):
                        self.close()
                return status, body_bytes
            except (OSError, http_client.HTTPException) as exc:
                last_error = exc
                safe_to_fallback = False
                self.close()
                # A lost response does not mean the server stopped computing.
                if attempt or not self._server_supports_request_deduplication():
                    break
        raise ASRClientError(
            f"ASR server request failed: {last_error}",
            safe_to_fallback=safe_to_fallback,
        ) from last_error

    def _server_supports_request_deduplication(self):
        try:
            with request.urlopen(f"{self.endpoint}/health", timeout=min(self.timeout, 1.0)) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return isinstance(payload, dict) and payload.get("request_deduplication") is True
        except (OSError, ValueError):
            return False

    def model_state(self):
        return self._get_state("/v1/model-state")

    def health(self):
        """Inspect compatibility without starting ASR or loading a model."""
        return self._get_state("/health")

    def _get_state(self, path):
        try:
            with request.urlopen(f"{self.endpoint}{path}", timeout=min(self.timeout, 1.0)) as response:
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
