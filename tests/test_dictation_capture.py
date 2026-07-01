import unittest
import ast
import inspect
import threading
from pathlib import Path

import dictation_capture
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
    def test_dictation_app_uses_bounded_stream_release(self):
        source = (Path(__file__).resolve().parents[1] / "dictation_app.py").read_text()

        self.assertIn("release_stream_best_effort(", source)
        self.assertIn('_force_stop_dictation_capture("right-command re-press")', source)
        self.assertIn("stream.start()", source)
        self.assertNotIn("with sd.InputStream", source)

    def test_force_stop_does_not_abort_stream_from_hotkey_handler(self):
        source = (Path(__file__).resolve().parents[1] / "dictation_app.py").read_text()
        tree = ast.parse(source)
        force_stop = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_force_stop_dictation_capture"
        )
        called_methods = {
            node.func.attr
            for node in ast.walk(force_stop)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }

        self.assertNotIn("_abort_active_dictation_stream", called_methods)
        self.assertNotIn("release_stream_best_effort", called_methods)
        self.assertIn("_schedule_active_dictation_stream_release", called_methods)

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

    def test_does_not_block_read_when_audio_chunk_is_not_available(self):
        events = []
        frames = []

        class Stream:
            read_available = 0

            def read(self, size):
                raise AssertionError("read should not be called without enough frames")

        ready = append_chunk_after_capture_ready(
            Stream(),
            frames,
            block_size=512,
            capture_ready=False,
            on_capture_ready=lambda: events.append("ready"),
            on_wait=lambda: events.append("wait"),
        )

        self.assertFalse(ready)
        self.assertEqual(events, ["wait"])
        self.assertEqual(frames, [])

    def test_reads_when_audio_chunk_is_available(self):
        events = []
        frames = []

        class Stream(_Stream):
            read_available = 512

        ready = append_chunk_after_capture_ready(
            Stream(events),
            frames,
            block_size=512,
            capture_ready=False,
            on_capture_ready=lambda: events.append("ready"),
            on_wait=lambda: events.append("wait"),
        )

        self.assertTrue(ready)
        self.assertEqual(events, [("read", 512), "ready", "copy"])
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

    def test_abort_stream_best_effort_times_out(self):
        self.assertIn("timeout_seconds", inspect.signature(abort_stream_best_effort).parameters)

        events = []
        started = []
        release = threading.Event()

        class Stream:
            def abort(self):
                started.append(True)
                release.wait(timeout=1)

        try:
            self.assertFalse(
                abort_stream_best_effort(
                    Stream(),
                    log=events.append,
                    timeout_seconds=0.01,
                )
            )
            self.assertTrue(started)
            self.assertEqual(
                events,
                ["dictation stream abort timed out after 0.01s"],
            )
        finally:
            release.set()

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

    def test_close_stream_best_effort_times_out(self):
        self.assertIn("timeout_seconds", inspect.signature(close_stream_best_effort).parameters)

        events = []
        started = []
        release = threading.Event()

        class Stream:
            def close(self):
                started.append(True)
                release.wait(timeout=1)

        try:
            self.assertFalse(
                close_stream_best_effort(
                    Stream(),
                    log=events.append,
                    timeout_seconds=0.01,
                )
            )
            self.assertTrue(started)
            self.assertEqual(
                events,
                ["dictation stream close timed out after 0.01s"],
            )
        finally:
            release.set()

    def test_release_stream_best_effort_aborts_before_closing(self):
        release_stream_best_effort = getattr(
            dictation_capture,
            "release_stream_best_effort",
            None,
        )
        self.assertTrue(callable(release_stream_best_effort))

        events = []

        class Stream:
            def abort(self):
                events.append("abort")

            def close(self):
                events.append("close")

        self.assertTrue(release_stream_best_effort(Stream(), log=events.append))
        self.assertEqual(events, ["abort", "close"])

    def test_release_stream_best_effort_closes_after_abort_timeout(self):
        self.assertIn(
            "abort_timeout_seconds",
            inspect.signature(dictation_capture.release_stream_best_effort).parameters,
        )

        events = []
        release = threading.Event()

        class Stream:
            def abort(self):
                release.wait(timeout=1)

            def close(self):
                events.append("close")

        try:
            self.assertTrue(
                dictation_capture.release_stream_best_effort(
                    Stream(),
                    log=events.append,
                    abort_timeout_seconds=0.01,
                )
            )
            self.assertEqual(
                events,
                ["dictation stream abort timed out after 0.01s", "close"],
            )
        finally:
            release.set()


if __name__ == "__main__":
    unittest.main()
