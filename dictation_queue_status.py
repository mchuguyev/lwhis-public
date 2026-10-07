"""Observe ASR queue state without blocking dictation."""

import json
import os
import threading
from urllib import error, parse, request

from asr_server_process import asr_server_endpoint


FIRST_STATUS_CHECK_SECONDS = 0.1
SECOND_ATTEMPT_FIRST_STATUS_CHECK_SECONDS = 0.25
UNKNOWN_STATUS_POLL_SECONDS = 0.1
QUEUED_STATUS_POLL_SECONDS = 0.25


def request_status(request_id, *, endpoint=None, timeout=0.1):
    endpoint = (endpoint or asr_server_endpoint()).rstrip("/")
    url = f"{endpoint}/v1/request-status?{parse.urlencode({'request_id': request_id})}"
    try:
        with request.urlopen(url, timeout=timeout) as response:
            payload = json.load(response)
    except (OSError, error.URLError, ValueError):
        return None
    status = payload.get("status") if isinstance(payload, dict) else None
    return status if status in {"unknown", "queued", "running", "completed"} else None


def monitor_request_queue(
    request_id,
    stop,
    on_queued,
    on_running,
    *,
    first_check_seconds=FIRST_STATUS_CHECK_SECONDS,
    unknown_poll_seconds=UNKNOWN_STATUS_POLL_SECONDS,
    poll_seconds=QUEUED_STATUS_POLL_SECONDS,
    get_status=request_status,
):
    if stop.wait(first_check_seconds):
        return
    queued_shown = False
    while not stop.is_set():
        status = get_status(request_id)
        if stop.is_set():
            return
        if status is None:
            return
        if status == "queued" and not queued_shown:
            on_queued()
            queued_shown = True
        elif status in {"running", "completed"}:
            if status == "running" and not stop.is_set():
                on_running()
            return
        if stop.wait(poll_seconds if queued_shown else unknown_poll_seconds):
            return


def start_request_queue_monitor(
    request_id, *, on_queued, on_running, first_check_seconds=FIRST_STATUS_CHECK_SECONDS,
):
    if os.environ.get("LWHIS_ASR_DISABLE_SERVER", "").strip().lower() in {"1", "true", "yes", "on"}:
        return None
    stop = threading.Event()
    threading.Thread(
        target=monitor_request_queue,
        args=(request_id, stop, on_queued, on_running),
        kwargs={"first_check_seconds": first_check_seconds},
        name="lwhis-asr-queue-status",
        daemon=True,
    ).start()
    return stop
