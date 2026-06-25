"""Priority scheduler for serialized local ASR inference."""

from __future__ import annotations

import itertools
import queue
import threading

from asr import ASR_PRIORITY_HIGH


class _Job:
    def __init__(self, func):
        self.func = func
        self.done = threading.Event()
        self.result = None
        self.error = None


class ASRRequestScheduler:
    def __init__(self):
        self._queue = queue.PriorityQueue()
        self._sequence = itertools.count()
        self._closed = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def submit(self, priority, func):
        if self._closed:
            raise RuntimeError("ASR scheduler is shut down")
        job = _Job(func)
        rank = 0 if priority == ASR_PRIORITY_HIGH else 10
        self._queue.put((rank, next(self._sequence), job))
        job.done.wait()
        if job.error is not None:
            raise job.error
        return job.result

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
                job.result = job.func()
            except Exception as exc:
                job.error = exc
            finally:
                job.done.set()
