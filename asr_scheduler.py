"""Priority scheduler for serialized local ASR inference."""

from __future__ import annotations

import itertools
import heapq
import math
import threading
import time

from asr import ASR_PRIORITY_HIGH


DEFAULT_MAX_PENDING_REQUESTS = 64
DEFAULT_QUEUE_WAIT_SECONDS = 900.0


class ASRQueueFullError(RuntimeError):
    pass


class ASRQueueTimeoutError(RuntimeError):
    pass


class ASRRequestCancelledError(RuntimeError):
    pass


class _Job:
    def __init__(self, func, *, queue_timeout_seconds, cancelled):
        self.func = func
        self.done = threading.Event()
        self.result = None
        self.error = None
        self.queued_at = time.perf_counter()
        self.started_at = None
        self.finished_at = None
        self.deadline = self.queued_at + queue_timeout_seconds
        self.cancelled = cancelled

    def should_cancel(self):
        if self.cancelled is None:
            return False
        try:
            return bool(self.cancelled())
        except Exception:
            return False


class ASRRequestScheduler:
    def __init__(self, *, max_pending=DEFAULT_MAX_PENDING_REQUESTS,
                 queue_wait_seconds=DEFAULT_QUEUE_WAIT_SECONDS, reserved_high=4):
        self._max_pending = max(1, int(max_pending))
        self._reserved_high = min(max(0, int(reserved_high)), self._max_pending - 1)
        self._queue_wait_seconds = self._validate_wait(queue_wait_seconds)
        self._queue = []
        self._condition = threading.Condition()
        self._sequence = itertools.count()
        self._closed = False
        self._active_job = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    @staticmethod
    def _validate_wait(value):
        value = float(value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("ASR queue wait timeout must be finite and positive")
        return value

    def snapshot(self):
        with self._condition:
            return {"pending": len(self._queue), "max_pending": self._max_pending,
                    "running": self._active_job is not None, "closed": self._closed}

    def submit(self, priority, func, **kwargs):
        result, _timing = self.submit_with_timing(priority, func, **kwargs)
        return result

    def submit_with_timing(self, priority, func, *, queue_timeout_seconds=None, cancelled=None):
        timeout = self._queue_wait_seconds if queue_timeout_seconds is None else self._validate_wait(queue_timeout_seconds)
        job = _Job(func, queue_timeout_seconds=timeout, cancelled=cancelled)
        rank = 0 if priority == ASR_PRIORITY_HIGH else 10
        with self._condition:
            if self._closed:
                raise RuntimeError("ASR scheduler is shut down")
            limit = self._max_pending if rank == 0 else self._max_pending - self._reserved_high
            if len(self._queue) >= limit:
                raise ASRQueueFullError("ASR request queue is full")
            heapq.heappush(self._queue, (rank, next(self._sequence), job))
            self._condition.notify()
        while not job.done.wait(0.05):
            error = None
            if job.should_cancel():
                error = ASRRequestCancelledError("ASR request cancelled before inference")
            elif time.perf_counter() >= job.deadline:
                error = ASRQueueTimeoutError("ASR request timed out waiting for inference")
            if error is not None:
                self._cancel_pending(job, error)
        if job.error is not None:
            raise job.error
        started_at = job.started_at or job.queued_at
        finished_at = job.finished_at or time.perf_counter()
        return job.result, {
            "queue_wait_seconds": max(0.0, started_at - job.queued_at),
            "processing_seconds": max(0.0, finished_at - started_at),
        }

    def shutdown(self):
        with self._condition:
            self._closed = True
            for _rank, _sequence, job in self._queue:
                self._finish_cancelled(job, ASRRequestCancelledError("ASR scheduler is shut down"))
            self._queue.clear()
            self._condition.notify_all()
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=1)

    @staticmethod
    def _finish_cancelled(job, error):
        job.error = error
        job.func = None
        job.cancelled = None
        job.finished_at = time.perf_counter()
        job.done.set()

    def _cancel_pending(self, job, error):
        with self._condition:
            # Cancellation never interrupts a decode that already owns the model.
            if job.started_at is not None or job.done.is_set():
                return
            self._queue = [entry for entry in self._queue if entry[2] is not job]
            heapq.heapify(self._queue)
            self._finish_cancelled(job, error)

    def _worker(self):
        while True:
            with self._condition:
                while not self._queue and not self._closed:
                    self._condition.wait()
                if not self._queue:
                    return
                _rank, _sequence, job = heapq.heappop(self._queue)
                if job.should_cancel():
                    self._finish_cancelled(job, ASRRequestCancelledError("ASR request cancelled before inference"))
                    continue
                if time.perf_counter() >= job.deadline:
                    self._finish_cancelled(job, ASRQueueTimeoutError("ASR request timed out waiting for inference"))
                    continue
                job.started_at = time.perf_counter()
                self._active_job = job
            try:
                job.result = job.func()
            except Exception as exc:
                job.error = exc
            finally:
                with self._condition:
                    job.func = None
                    job.cancelled = None
                    job.finished_at = time.perf_counter()
                    self._active_job = None
                    job.done.set()
