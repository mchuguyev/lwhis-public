import unittest

from main_thread_callbacks import main_thread_callback


class MainThreadCallbackTests(unittest.TestCase):
    def test_callback_is_scheduled_instead_of_called_inline(self):
        scheduled = []
        calls = []

        callback = main_thread_callback(
            scheduled.append,
            lambda value, *, key=None: calls.append((value, key)),
        )

        callback("recording", key="call-1")

        self.assertEqual(calls, [])
        self.assertEqual(len(scheduled), 1)

        scheduled[0]()

        self.assertEqual(calls, [("recording", "call-1")])

    def test_missing_callback_is_noop(self):
        scheduled = []
        callback = main_thread_callback(scheduled.append, None)

        callback("recording")

        self.assertEqual(scheduled, [])

    def test_scheduled_callback_logs_exception_instead_of_reraising(self):
        scheduled = []
        logs = []

        def fail():
            raise RuntimeError("broken ui callback")

        callback = main_thread_callback(
            scheduled.append,
            fail,
            log=logs.append,
            label="live.state",
        )

        callback()
        scheduled[0]()

        self.assertEqual(len(logs), 1)
        self.assertIn("[ui] live.state callback failed", logs[0])
        self.assertIn("RuntimeError: broken ui callback", logs[0])


if __name__ == "__main__":
    unittest.main()
