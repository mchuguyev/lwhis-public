import unittest

from window_state import DEFAULT_WINDOW_FRAME, normalize_window_frame


class WindowStateTests(unittest.TestCase):
    def test_normalize_window_frame_accepts_reasonable_values(self):
        self.assertEqual(normalize_window_frame([10, 20, 900, 700]), [10.0, 20.0, 900.0, 700.0])

    def test_normalize_window_frame_rejects_tiny_or_invalid_values(self):
        self.assertEqual(normalize_window_frame([10, 20, 100, 50]), DEFAULT_WINDOW_FRAME)
        self.assertEqual(normalize_window_frame(None), DEFAULT_WINDOW_FRAME)


if __name__ == "__main__":
    unittest.main()
