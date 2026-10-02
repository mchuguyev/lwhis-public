import threading
import time
import unittest
from unittest.mock import Mock

from asr import ASR_PRIORITY_BULK, ASR_PRIORITY_HIGH


class ASRSchedulerTests(unittest.TestCase):
    def test_high_priority_runs_before_waiting_bulk_request(self):
        from asr_scheduler import ASRRequestScheduler

        scheduler = ASRRequestScheduler()
        release_first = threading.Event()
        first_started = threading.Event()
        results = []

        def first_bulk():
            first_started.set()
            release_first.wait(timeout=1)
            results.append("bulk-1")
            return "bulk-1"

        def second_bulk():
            results.append("bulk-2")
            return "bulk-2"

        def high():
            results.append("high")
            return "high"

        first_thread = threading.Thread(
            target=lambda: scheduler.submit(ASR_PRIORITY_BULK, first_bulk)
        )
        first_thread.start()
        self.assertTrue(first_started.wait(timeout=1))

        second_thread = threading.Thread(
            target=lambda: scheduler.submit(ASR_PRIORITY_BULK, second_bulk)
        )
        high_thread = threading.Thread(
            target=lambda: scheduler.submit(ASR_PRIORITY_HIGH, high)
        )
        second_thread.start()
        high_thread.start()
        self._wait_pending(scheduler, 2)

        release_first.set()
        first_thread.join(timeout=1)
        second_thread.join(timeout=1)
        high_thread.join(timeout=1)
        scheduler.shutdown()
        self.assertEqual(results, ["bulk-1", "high", "bulk-2"])

    def _wait_pending(self, scheduler, count):
        deadline = time.monotonic() + 1
        while scheduler.snapshot()["pending"] != count and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(scheduler.snapshot()["pending"], count)

    def _submit_async(self, scheduler, func, *, priority=ASR_PRIORITY_BULK, **kwargs):
        outcomes = []

        def submit():
            try:
                outcomes.append(scheduler.submit(priority, func, **kwargs))
            except Exception as exc:
                outcomes.append(exc)

        worker = threading.Thread(target=submit)
        worker.start()
        return worker, outcomes

    def _block_scheduler(self, scheduler):
        entered, release = threading.Event(), threading.Event()

        def block():
            entered.set()
            release.wait(3)
            return "active completed"

        worker, outcomes = self._submit_async(scheduler, block)
        self.assertTrue(entered.wait(1))
        self.addCleanup(worker.join, 1)
        self.addCleanup(scheduler.shutdown)
        self.addCleanup(release.set)
        return release, worker, outcomes

    def test_queue_capacity_reserves_room_for_high_priority(self):
        from asr_scheduler import ASRRequestScheduler, ASRQueueFullError

        scheduler = ASRRequestScheduler(max_pending=2, reserved_high=1)
        release, active, _outcomes = self._block_scheduler(scheduler)
        bulk, bulk_outcomes = self._submit_async(scheduler, lambda: "bulk")
        self._wait_pending(scheduler, 1)
        with self.assertRaises(ASRQueueFullError):
            scheduler.submit(ASR_PRIORITY_BULK, lambda: "overflow")
        high, high_outcomes = self._submit_async(scheduler, lambda: "high", priority=ASR_PRIORITY_HIGH)
        self._wait_pending(scheduler, 2)
        with self.assertRaises(ASRQueueFullError):
            scheduler.submit(ASR_PRIORITY_HIGH, lambda: "overflow")
        release.set()
        for worker in (active, bulk, high):
            worker.join(1)
            self.assertFalse(worker.is_alive())
        self.assertEqual(bulk_outcomes, ["bulk"])
        self.assertEqual(high_outcomes, ["high"])

    def test_queue_timeout_does_not_run_or_retain_pending_callback(self):
        from asr_scheduler import ASRRequestScheduler, ASRQueueTimeoutError

        scheduler = ASRRequestScheduler()
        release, active, _outcomes = self._block_scheduler(scheduler)
        pending = Mock()
        with self.assertRaises(ASRQueueTimeoutError):
            scheduler.submit(ASR_PRIORITY_HIGH, pending, queue_timeout_seconds=0.03)
        self.assertEqual(scheduler.snapshot()["pending"], 0)
        release.set()
        active.join(1)
        pending.assert_not_called()

    def test_cancelled_pending_job_never_runs(self):
        from asr_scheduler import ASRRequestScheduler, ASRRequestCancelledError

        scheduler = ASRRequestScheduler()
        release, active, _outcomes = self._block_scheduler(scheduler)
        cancelled = threading.Event()
        pending = Mock()
        worker, outcomes = self._submit_async(scheduler, pending, cancelled=cancelled.is_set)
        self._wait_pending(scheduler, 1)
        cancelled.set()
        worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertIsInstance(outcomes[0], ASRRequestCancelledError)
        self.assertEqual(scheduler.snapshot()["pending"], 0)
        release.set()
        active.join(1)
        pending.assert_not_called()

    def test_started_inference_survives_timeout_and_cancellation(self):
        from asr_scheduler import ASRRequestScheduler

        scheduler = ASRRequestScheduler(queue_wait_seconds=0.02)
        entered, release, cancelled = threading.Event(), threading.Event(), threading.Event()

        def decode():
            entered.set()
            release.wait(2)
            return "completed"

        worker, outcomes = self._submit_async(scheduler, decode, cancelled=cancelled.is_set)
        try:
            self.assertTrue(entered.wait(1))
            cancelled.set()
            time.sleep(0.07)
            self.assertTrue(worker.is_alive())
        finally:
            release.set()
            worker.join(1)
            scheduler.shutdown()
        self.assertEqual(outcomes, ["completed"])

    def test_shutdown_cancels_pending_but_not_active_inference(self):
        from asr_scheduler import ASRRequestScheduler, ASRRequestCancelledError

        scheduler = ASRRequestScheduler()
        release, active, active_outcomes = self._block_scheduler(scheduler)
        pending = Mock()
        worker, outcomes = self._submit_async(scheduler, pending)
        self._wait_pending(scheduler, 1)
        shutdown = threading.Thread(target=scheduler.shutdown)
        shutdown.start()
        worker.join(1)
        self.assertIsInstance(outcomes[0], ASRRequestCancelledError)
        with self.assertRaises(RuntimeError):
            scheduler.submit(ASR_PRIORITY_HIGH, lambda: None)
        release.set()
        active.join(1)
        shutdown.join(1)
        self.assertEqual(active_outcomes, ["active completed"])
        pending.assert_not_called()

    def test_invalid_timeouts_are_rejected_before_enqueue(self):
        from asr_scheduler import ASRRequestScheduler

        scheduler = ASRRequestScheduler()
        self.addCleanup(scheduler.shutdown)
        for value in (0, -1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                scheduler.submit(ASR_PRIORITY_BULK, lambda: None, queue_timeout_seconds=value)

    def test_submit_returns_result_and_reraises_errors(self):
        from asr_scheduler import ASRRequestScheduler

        scheduler = ASRRequestScheduler()
        self.assertEqual(scheduler.submit(ASR_PRIORITY_BULK, lambda: "ok"), "ok")

        with self.assertRaises(ValueError):
            scheduler.submit(ASR_PRIORITY_HIGH, lambda: (_ for _ in ()).throw(ValueError("bad")))

        scheduler.shutdown()


if __name__ == "__main__":
    unittest.main()
