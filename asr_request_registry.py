"""Coalesce retries of the same ASR request, including requests still running."""

from collections import OrderedDict
from copy import deepcopy
import threading
import time


class _Record:
    def __init__(self, fingerprint):
        self.fingerprint = fingerprint
        self.done = threading.Event()
        self.result = None
        self.error = None
        self.completed_at = None


class ASRRequestRegistry:
    def __init__(self, *, max_completed=128, retention_seconds=1800.0, clock=time.monotonic):
        self._records = OrderedDict()
        self._lock = threading.Lock()
        self._max_completed = max_completed
        self._retention_seconds = retention_seconds
        self._clock = clock

    def _prune(self):
        completed = [key for key, record in self._records.items() if record.done.is_set()]
        for key in completed:
            record = self._records[key]
            if self._clock() - record.completed_at >= self._retention_seconds:
                del self._records[key]
        cached = [record for record in self._records.values()
                  if record.done.is_set() and record.error is None]
        for record in cached[:max(0, len(cached) - self._max_completed)]:
            record.result = None
            record.error = (RuntimeError, ("ASR request completed; cached result is no longer available",))

    def execute(self, request_id, fingerprint, func):
        if not request_id:
            return func()
        with self._lock:
            self._prune()
            record = self._records.get(request_id)
            owner = record is None
            if owner:
                record = _Record(fingerprint)
                self._records[request_id] = record
            elif record.fingerprint != fingerprint:
                raise ValueError("ASR request ID was reused with a different payload")
        if owner:
            try:
                record.result = func()
            except Exception as exc:
                # Store no traceback: it can retain the full audio and request handler.
                record.error = (type(exc), tuple(str(arg) for arg in exc.args))
            finally:
                with self._lock:
                    record.completed_at = self._clock()
                    record.done.set()
                    self._prune()
        else:
            record.done.wait()
        if record.error is not None:
            error_type, args = record.error
            try:
                error = error_type(*args)
            except Exception:
                error = RuntimeError("; ".join(args))
            raise error
        return deepcopy(record.result)
