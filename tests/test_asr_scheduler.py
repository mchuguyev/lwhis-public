import threading
import unittest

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

        release_first.set()
        first_thread.join(timeout=1)
        second_thread.join(timeout=1)
        high_thread.join(timeout=1)
        scheduler.shutdown()

        self.assertEqual(results, ["bulk-1", "high", "bulk-2"])

    def test_submit_returns_result_and_reraises_errors(self):
        from asr_scheduler import ASRRequestScheduler

        scheduler = ASRRequestScheduler()
        self.assertEqual(scheduler.submit(ASR_PRIORITY_BULK, lambda: "ok"), "ok")

        with self.assertRaises(ValueError):
            scheduler.submit(ASR_PRIORITY_HIGH, lambda: (_ for _ in ()).throw(ValueError("bad")))

        scheduler.shutdown()


if __name__ == "__main__":
    unittest.main()
