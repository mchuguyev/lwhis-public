"""Small helpers for ordinary dictation capture loops."""


def abort_stream_best_effort(stream, *, log=None):
    """Ask PortAudio to release the input stream immediately during shutdown."""
    abort = getattr(stream, "abort", None)
    if not callable(abort):
        return False
    try:
        abort()
        return True
    except Exception as exc:
        if log:
            log(f"dictation stream abort failed: {exc}")
        return False


def close_stream_best_effort(stream, *, log=None):
    close = getattr(stream, "close", None)
    if not callable(close):
        return False
    try:
        close()
        return True
    except Exception as exc:
        if log:
            log(f"dictation stream close failed: {exc}")
        return False


def append_chunk_after_capture_ready(
    stream,
    frames,
    *,
    block_size,
    capture_ready,
    on_capture_ready,
):
    """Read one audio chunk, announce readiness after the first successful read."""
    chunk, _ = stream.read(block_size)
    if not capture_ready:
        on_capture_ready()
        capture_ready = True
    frames.append(chunk.copy())
    return capture_ready
