import threading
import unittest

from dictation_device_query import query_devices_with_timeout


class DictationDeviceQueryTests(unittest.TestCase):
    def setUp(self):
        self.devices = [
            {"name": "MacBook Pro Microphone", "max_input_channels": 1},
            {"name": "BlackHole 2ch", "max_input_channels": 2},
        ]

    def test_query_devices_with_timeout_returns_devices(self):
        devices, ok = query_devices_with_timeout(
            lambda: self.devices,
            timeout_seconds=0.1,
        )

        self.assertTrue(ok)
        self.assertEqual(devices, self.devices)

    def test_query_devices_with_timeout_falls_back_when_query_hangs(self):
        release = threading.Event()
        logs = []
        fallback = [{"name": "Cached Mic", "max_input_channels": 1}]

        def slow_query():
            release.wait(1.0)
            return self.devices

        try:
            devices, ok = query_devices_with_timeout(
                slow_query,
                timeout_seconds=0.01,
                fallback=fallback,
                log=logs.append,
            )
        finally:
            release.set()

        self.assertFalse(ok)
        self.assertEqual(devices, fallback)
        self.assertTrue(any("audio device query timed out" in message for message in logs))

    def test_query_devices_with_timeout_falls_back_on_error(self):
        logs = []
        fallback = [{"name": "Cached Mic", "max_input_channels": 1}]

        def failing_query():
            raise RuntimeError("portaudio unavailable")

        devices, ok = query_devices_with_timeout(
            failing_query,
            timeout_seconds=0.1,
            fallback=fallback,
            log=logs.append,
        )

        self.assertFalse(ok)
        self.assertEqual(devices, fallback)
        self.assertTrue(any("portaudio unavailable" in message for message in logs))


if __name__ == "__main__":
    unittest.main()
