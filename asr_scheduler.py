"""Priority scheduler for serialized local ASR inference."""

from __future__ import annotations

import itertools
import queue
import threading
import time

from asr import ASR_PRIORITY_HIGH


class _Job:
    def __init__(self, func):
        self.func = func
        self.done = threading.Event()
        self.result = None
        self.error = None
        self.queued_at = time.perf_counter()
        self.started_at = None
        self.finished_at = None


class ASRRequestScheduler:
    def __init__(self):
        self._queue = queue.PriorityQueue()
        self._sequence = itertools.count()
        self._closed = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def submit(self, priority, func):
        result, _timing = self.submit_with_timing(priority, func)
        return result

    def submit_with_timing(self, priority, func):
        if self._closed:
            raise RuntimeError("ASR scheduler is shut down")
        job = _Job(func)
        rank = 0 if priority == ASR_PRIORITY_HIGH else 10
        self._queue.put((rank, next(self._sequence), job))
        job.done.wait()
        if job.error is not None:
            raise job.error
        started_at = job.started_at or job.queued_at
        finished_at = job.finished_at or time.perf_counter()
        return job.result, {
            "queue_wait_seconds": max(0.0, started_at - job.queued_at),
            "processing_seconds": max(0.0, finished_at - started_at),
        }

    def shutdown(self):
        self._closed = True
        self._queue.put((100, next(self._sequence), None))
        self._thread.join(timeout=1)

    def _worker(self):
        while True:
            _rank, _sequence, job = self._queue.get()
            if job is None:
                return
            try:
                job.started_at = time.perf_counter()
                job.result = job.func()
            except Exception as exc:
                job.error = exc
            finally:
                job.finished_at = time.perf_counter()
                job.done.set()
