import unittest
from pathlib import Path

from dictation_capture import (
    append_chunk_after_capture_ready,
    abort_stream_best_effort,
    close_stream_best_effort,
)


class _Chunk:
    def __init__(self, events):
        self._events = events

    def copy(self):
        self._events.append("copy")
        return "copied-chunk"


class _Stream:
    def __init__(self, events):
        self._events = events

    def read(self, size):
        self._events.append(("read", size))
        return _Chunk(self._events), None


class DictationCaptureTests(unittest.TestCase):
    def test_dictation_app_avoids_blocking_input_stream_context_shutdown(self):
        source = (Path(__file__).resolve().parents[1] / "dictation_app.py").read_text()

        self.assertIn("close_stream_best_effort(", source)
        self.assertIn("stream.start()", source)
        self.assertNotIn("abort_stream_best_effort(stream", source)
        self.assertNotIn("with sd.InputStream", source)

    def test_marks_capture_ready_after_first_audio_read_before_appending(self):
        events = []
        frames = []

        ready = append_chunk_after_capture_ready(
            _Stream(events),
            frames,
            block_size=512,
            capture_ready=False,
            on_capture_ready=lambda: events.append("ready"),
        )

        self.assertTrue(ready)
        self.assertEqual(events, [("read", 512), "ready", "copy"])
        self.assertEqual(frames, ["copied-chunk"])

    def test_does_not_fire_ready_callback_after_capture_is_already_ready(self):
        events = []
        frames = []

        ready = append_chunk_after_capture_ready(
            _Stream(events),
            frames,
            block_size=512,
            capture_ready=True,
            on_capture_ready=lambda: events.append("ready"),
        )

        self.assertTrue(ready)
        self.assertEqual(events, [("read", 512), "copy"])
        self.assertEqual(frames, ["copied-chunk"])

    def test_abort_stream_best_effort_uses_abort_method(self):
        events = []

        class Stream:
            def abort(self):
                events.append("abort")

        self.assertTrue(abort_stream_best_effort(Stream(), log=events.append))
        self.assertEqual(events, ["abort"])

    def test_abort_stream_best_effort_logs_failures(self):
        events = []

        class Stream:
            def abort(self):
                raise RuntimeError("blocked")

        self.assertFalse(abort_stream_best_effort(Stream(), log=events.append))
        self.assertEqual(events, ["dictation stream abort failed: blocked"])

    def test_close_stream_best_effort_closes_without_stopping_or_aborting(self):
        events = []

        class Stream:
            def stop(self):
                events.append("stop")
                raise RuntimeError("stop should not be called")

            def abort(self):
                events.append("abort")
                raise RuntimeError("abort should not be called")

            def close(self):
                events.append("close")

        self.assertTrue(close_stream_best_effort(Stream(), log=events.append))
        self.assertEqual(events, ["close"])

    def test_close_stream_best_effort_logs_failures(self):
        events = []

        class Stream:
            def close(self):
                raise RuntimeError("blocked")

        self.assertFalse(close_stream_best_effort(Stream(), log=events.append))
        self.assertEqual(events, ["dictation stream close failed: blocked"])


if __name__ == "__main__":
    unittest.main()
