"""Helpers for routing callbacks back to the UI/main thread."""

import traceback


def main_thread_callback(schedule, callback, *, log=None, label="callback"):
    """Return a callback that schedules work instead of running it inline."""
    if callback is None:
        return lambda *args, **kwargs: None

    def wrapped(*args, **kwargs):
        def run():
            try:
                callback(*args, **kwargs)
            except Exception:
                if log:
                    log(f"[ui] {label} callback failed:\n{traceback.format_exc()}")

        schedule(run)

    return wrapped
