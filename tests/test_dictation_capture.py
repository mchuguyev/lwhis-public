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
    should_abort_capture_startup,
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
    def test_dictation_app_uses_disposable_capture_worker(self):
        source = (Path(__file__).resolve().parents[1] / "dictation_app.py").read_text()

        self.assertIn("DictationCaptureWorkerProcess(", source)
        self.assertIn("decode_audio_chunk_event(", source)
        self.assertIn("query_devices_with_worker(", source)
        self.assertIn("def _finish_dictation_capture_worker_async", source)
        self.assertIn('_force_stop_dictation_capture("right-command re-press")', source)
        self.assertNotIn("import sounddevice as sd", source)
        self.assertNotIn("sd.InputStream", source)

    def test_capture_startup_abort_predicate_only_matches_not_ready_capture(self):
        self.assertTrue(should_abort_capture_startup(
            recording=True,
            capture_ready=False,
            pending_state="idle",
            thread_active=False,
        ))
        self.assertTrue(should_abort_capture_startup(
            recording=False,
            capture_ready=False,
            pending_state="recording",
            thread_active=False,
        ))
        self.assertTrue(should_abort_capture_startup(
            recording=False,
            capture_ready=False,
            pending_state="idle",
            thread_active=True,
        ))
        self.assertFalse(should_abort_capture_startup(
            recording=True,
            capture_ready=True,
            pending_state="recording",
            thread_active=True,
        ))
        self.assertFalse(should_abort_capture_startup(
            recording=False,
            capture_ready=False,
            pending_state="idle",
            thread_active=False,
        ))

    def test_dictation_app_uses_startup_watchdog_and_generation_fence(self):
        source = (Path(__file__).resolve().parents[1] / "dictation_app.py").read_text()

        self.assertIn("DICTATION_CAPTURE_STARTUP_TIMEOUT_SECONDS = 4.0", source)
        self.assertIn("_start_dictation_capture_startup_watchdog(generation, startup_started_at)", source)
        self.assertIn("self._abort_dictation_capture_startup_if_pending", source)
        self.assertIn("should_abort_capture_startup(", source)
        self.assertIn("self._dictation_capture_generation += 1", source)
        self.assertIn("args=(generation,)", source)
        self.assertIn("self._dictation_capture_ready = True", source)
        self.assertIn("_cancel_dictation_capture_startup_watchdog(generation)", source)
        self.assertIn("_restore_audio_duck_async(startup_started_at=startup_started_at)", source)
        self.assertIn("stale capture finished", source)
        self.assertIn("frames = []", source)
        self.assertIn("self._frames = frames", source)

    def test_hotkey_release_force_stops_pending_capture_state(self):
        source = (Path(__file__).resolve().parents[1] / "dictation_app.py").read_text()
        tree = ast.parse(source)
        setup = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_setup_key_monitor"
        )
        setup_source = ast.get_source_segment(source, setup)

        self.assertIn('self._pending_state == "recording"', setup_source)
        self.assertIn('_force_stop_dictation_capture("right-command release")', setup_source)

    def test_record_thread_schedules_audio_duck_after_stream_start(self):
        source = (Path(__file__).resolve().parents[1] / "dictation_app.py").read_text()
        tree = ast.parse(source)
        record_thread = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_record_thread"
        )
        method_calls = [
            node.func.attr
            for node in ast.walk(record_thread)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        ]

        self.assertIn("_begin_audio_duck_async", method_calls)
        self.assertIn("start", method_calls)
        self.assertLess(method_calls.index("start"), method_calls.index("_begin_audio_duck_async"))

    def test_record_thread_uses_cached_device_query_for_recording_start(self):
        source = (Path(__file__).resolve().parents[1] / "dictation_app.py").read_text()

        self.assertIn('_query_devices(prefer_cache=True, reason="record_start")', source)
        self.assertIn("device query skipped", source)

    def test_hold_threshold_is_shorter_than_short_hold_discard_window(self):
        source = (Path(__file__).resolve().parents[1] / "dictation_app.py").read_text()
        tree = ast.parse(source)
        assignments = {
            target.id: ast.literal_eval(node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Name)
            and target.id in {"HOLD_THRESHOLD", "DICTATION_SHORT_HOLD_CANCEL_SECONDS"}
        }

        self.assertLess(assignments["HOLD_THRESHOLD"], 0.2)
        self.assertGreater(
            assignments["DICTATION_SHORT_HOLD_CANCEL_SECONDS"],
            assignments["HOLD_THRESHOLD"],
        )
        self.assertIn(
            "transcribe skipped short hold",
            source,
        )

    def test_async_duck_skips_default_input_blackhole_lookup(self):
        source = (Path(__file__).resolve().parents[1] / "dictation_app.py").read_text()
        tree = ast.parse(source)
        method = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_dictation_input_is_blackhole"
        )

        self.assertIsInstance(method.body[0], ast.If)
        self.assertIn("_dictation_input_index", ast.unparse(method.body[0].test))
        self.assertIsInstance(method.body[0].body[0], ast.Return)
        self.assertEqual(ast.literal_eval(method.body[0].body[0].value), False)

    def test_async_duck_skips_when_audio_mode_is_off(self):
        source = (Path(__file__).resolve().parents[1] / "dictation_app.py").read_text()
        tree = ast.parse(source)
        method = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_begin_audio_duck_async"
        )
        method_source = ast.unparse(method)

        self.assertIn("self._audio_mode == AUDIO_MODE_OFF", method_source)
        self.assertIn("'audio duck skipped'", method_source)
        self.assertIn("reason='off'", method_source)

    def test_restore_audio_duck_invalidates_pending_async_duck(self):
        source = (Path(__file__).resolve().parents[1] / "dictation_app.py").read_text()
        tree = ast.parse(source)
        method = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_restore_audio_duck"
        )
        method_source = ast.unparse(method)

        self.assertIn("with self._audio_duck_lock", method_source)
        self.assertIn("self._audio_duck_generation += 1", method_source)
        self.assertIn("self._audio_ducker.restore()", method_source)

    def test_record_thread_schedules_release_audio_feedback_off_critical_path(self):
        source = (Path(__file__).resolve().parents[1] / "dictation_app.py").read_text()
        tree = ast.parse(source)
        record_thread = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_record_thread"
        )
        record_source = ast.get_source_segment(source, record_thread)

        self.assertIn("self._finish_capture_audio_feedback_async(", record_source)
        self.assertIn("play_end_cue=capture_started", record_source)
        self.assertIn(
            'self._finish_dictation_capture_worker_async(\n                    worker,\n                    "capture finished",',
            record_source,
        )
        self.assertNotIn("play_audio_cue(AUDIO_CUE_DICTATION_END)", record_source)
        self.assertNotIn("self._restore_audio_duck()", record_source)
        self.assertLess(
            record_source.index("self._finish_capture_audio_feedback_async("),
            record_source.index("self._transcribe("),
        )
        self.assertLess(
            record_source.index("self._finish_dictation_capture_worker_async("),
            record_source.index("self._transcribe("),
        )

    def test_failed_worker_release_does_not_restart_app(self):
        source = (Path(__file__).resolve().parents[1] / "dictation_app.py").read_text()
        tree = ast.parse(source)
        finish_method = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and node.name == "_finish_dictation_capture_worker_async"
        )
        record_thread = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_record_thread"
        )
        finish_source = ast.get_source_segment(source, finish_method)
        record_source = ast.get_source_segment(source, record_thread)

        self.assertIn("worker.finish_async(", finish_source)
        self.assertIn("_clear_active_dictation_capture_worker(worker)", finish_source)
        self.assertIn("forced=", finish_source)
        self.assertNotIn("_restart_application(", finish_source)
        self.assertNotIn("_dictation_result_delivery_active", record_source)
        self.assertLess(
            record_source.index("self._finish_dictation_capture_worker_async("),
            record_source.index("self._transcribe("),
        )

    def test_capture_audio_feedback_restores_volume_before_pop_cue(self):
        source = (Path(__file__).resolve().parents[1] / "dictation_app.py").read_text()
        tree = ast.parse(source)
        method = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_finish_capture_audio_feedback_async"
        )
        method_source = ast.get_source_segment(source, method)

        self.assertIn("self._restore_audio_duck_async(", method_source)
        self.assertIn("on_restored=play_end_after_restore", method_source)
        self.assertIn("play_audio_cue_async(AUDIO_CUE_DICTATION_END", method_source)

    def test_capture_start_audio_feedback_uses_async_cue(self):
        source = (Path(__file__).resolve().parents[1] / "dictation_app.py").read_text()
        tree = ast.parse(source)
        record_thread = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_record_thread"
        )
        record_source = ast.get_source_segment(source, record_thread)

        self.assertIn("play_audio_cue_async(AUDIO_CUE_DICTATION_START", record_source)
        self.assertIn("dictation start cue completed", record_source)
        self.assertNotIn("play_audio_cue(AUDIO_CUE_DICTATION_START)", record_source)
        self.assertNotIn("play_audio_cue,", source)

    def test_force_stop_requests_worker_release_from_hotkey_handler(self):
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
        self.assertIn("_finish_active_dictation_capture_worker_async", called_methods)
        self.assertNotIn("_restart_application", called_methods)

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
