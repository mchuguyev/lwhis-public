import threading
import gc
import unittest
import weakref
from unittest.mock import Mock

from asr_request_registry import ASRRequestRegistry


class ASRRequestRegistryTests(unittest.TestCase):
    def test_cancellation_can_arrive_before_request_and_is_bounded_by_retention(self):
        now = [0.0]
        registry = ASRRequestRegistry(retention_seconds=10, clock=lambda: now[0])
        self.assertTrue(registry.cancel("future-request"))
        self.assertTrue(registry.cancellation_requested("future-request"))
        registry.execute("completed", "same", lambda: {})
        self.assertFalse(registry.cancel("completed"))
        now[0] = 11
        registry.cancel("new-request")
        self.assertFalse(registry.cancellation_requested("future-request"))
        for request_id in (None, "", "x" * 129):
            with self.assertRaises(ValueError):
                registry.cancel(request_id)

    def test_concurrent_retries_share_one_computation(self):
        registry = ASRRequestRegistry()
        entered, release = threading.Event(), threading.Event()
        results = []

        def compute():
            entered.set()
            release.wait(2)
            return {"text": "hello"}

        func = Mock(side_effect=compute)
        threads = [threading.Thread(target=lambda: results.append(registry.execute("id", "same", func)))
                   for _ in range(2)]
        threads[0].start()
        self.assertTrue(entered.wait(1))
        threads[1].start()
        release.set()
        for thread in threads:
            thread.join(2)
            self.assertFalse(thread.is_alive())
        func.assert_called_once()
        self.assertEqual(results, [{"text": "hello"}] * 2)
        results[0]["text"] = "changed"
        self.assertEqual(registry.execute("id", "same", func)["text"], "hello")

    def test_reused_id_with_different_audio_is_rejected(self):
        registry = ASRRequestRegistry()
        registry.execute("id", "first", lambda: {})
        with self.assertRaises(ValueError):
            registry.execute("id", "other", lambda: {})

    def test_evicted_result_is_not_computed_again(self):
        registry = ASRRequestRegistry(max_completed=1)
        func = Mock(return_value={})
        registry.execute("first", "same", func)
        registry.execute("second", "same", func)
        with self.assertRaises(RuntimeError):
            registry.execute("first", "same", func)
        self.assertEqual(func.call_count, 2)

    def test_failed_computation_is_not_repeated(self):
        registry = ASRRequestRegistry()
        func = Mock(side_effect=ValueError("decode failed"))
        for _ in range(2):
            with self.assertRaises(ValueError):
                registry.execute("id", "same", func)
        func.assert_called_once()

    def test_cached_error_does_not_retain_request_locals_via_traceback(self):
        registry = ASRRequestRegistry()
        references = []

        class AudioOwner:
            pass

        def fail():
            audio_owner = AudioOwner()
            references.append(weakref.ref(audio_owner))
            raise ValueError("decode failed")

        with self.assertRaises(ValueError):
            registry.execute("id", "same", fail)
        gc.collect()
        self.assertIsNone(references[0]())
