"""Small helpers for ordinary dictation capture loops."""

import threading


def _call_stream_method_best_effort(
    stream,
    method_name,
    *,
    label,
    log=None,
    timeout_seconds=None,
):
    method = getattr(stream, method_name, None)
    if not callable(method):
        return False
    if timeout_seconds is None:
        try:
            method()
            return True
        except Exception as exc:
            if log:
                log(f"dictation stream {label} failed: {exc}")
            return False

    result = {"ok": False}

    def run_method():
        try:
            method()
            result["ok"] = True
        except Exception as exc:
            if log:
                log(f"dictation stream {label} failed: {exc}")

    thread = threading.Thread(target=run_method, daemon=True)
    thread.start()
    thread.join(timeout=float(timeout_seconds))
    if thread.is_alive():
        if log:
            log(f"dictation stream {label} timed out after {float(timeout_seconds):g}s")
        return False
    return bool(result["ok"])


def abort_stream_best_effort(stream, *, log=None, timeout_seconds=None):
    """Ask PortAudio to release the input stream immediately during shutdown."""
    return _call_stream_method_best_effort(
        stream,
        "abort",
        label="abort",
        log=log,
        timeout_seconds=timeout_seconds,
    )


def close_stream_best_effort(stream, *, log=None, timeout_seconds=None):
    return _call_stream_method_best_effort(
        stream,
        "close",
        label="close",
        log=log,
        timeout_seconds=timeout_seconds,
    )


def release_stream_best_effort(
    stream,
    *,
    log=None,
    abort_timeout_seconds=None,
    close_timeout_seconds=None,
):
    """Abort active capture before closing so cleanup cannot wait on input buffers."""
    abort_stream_best_effort(
        stream,
        log=log,
        timeout_seconds=abort_timeout_seconds,
    )
    return close_stream_best_effort(
        stream,
        log=log,
        timeout_seconds=close_timeout_seconds,
    )


def release_stream_async(
    stream,
    *,
    log=None,
    abort_timeout_seconds=None,
    close_timeout_seconds=None,
    on_finished=None,
):
    def run_release():
        ok = release_stream_best_effort(
            stream,
            log=log,
            abort_timeout_seconds=abort_timeout_seconds,
            close_timeout_seconds=close_timeout_seconds,
        )
        if on_finished is not None:
            on_finished(ok)

    thread = threading.Thread(target=run_release, daemon=True)
    thread.start()
    return thread


def should_abort_capture_startup(
    *,
    recording,
    capture_ready,
    pending_state,
    thread_active,
):
    return not bool(capture_ready) and (
        bool(recording)
        or pending_state == "recording"
        or bool(thread_active)
    )


def _enough_input_available(stream, block_size):
    if not hasattr(stream, "read_available"):
        return True
    try:
        return int(stream.read_available) >= int(block_size)
    except Exception:
        return True


def append_chunk_after_capture_ready(
    stream,
    frames,
    *,
    block_size,
    capture_ready,
    on_capture_ready,
    on_wait=None,
):
    """Read one audio chunk, announce readiness after the first successful read."""
    if not _enough_input_available(stream, block_size):
        if on_wait is not None:
            on_wait()
        return capture_ready
    chunk, _ = stream.read(block_size)
    if not capture_ready:
        on_capture_ready()
        capture_ready = True
    frames.append(chunk.copy())
    return capture_ready
