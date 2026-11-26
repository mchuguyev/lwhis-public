import ast
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from audio_duck import AudioDucker, VolumeController, VolumeRestoreObservation, AUDIO_MODE_DUCK
from tests.test_audio_duck import FakeRun
from tests.test_dictation_session import app_method


class Clock:
    def __init__(self):
        self.now = 100.0
        self.sleeps = []
        self.on_sleep = lambda: None

    def monotonic(self):
        return self.now

    def sleep(self, delay):
        self.sleeps.append(delay)
        self.now += delay
        self.on_sleep()


class AudioRestoreObservationTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.app = SimpleNamespace(
            _audio_duck_lock=threading.Lock(),
            _audio_duck_io_lock=threading.Lock(),
            _audio_duck_generation=0, _recording=False, _shutdown_requested=False,
            _log_startup_event=Mock(), _audio_ducker=Mock(),
        )
        self.observe = app_method("_observe_audio_duck_restore_async", {
            "time": self.clock, "threading": threading,
            "AUDIO_DUCK_RESTORE_OBSERVATION_OFFSETS_SECONDS": (0.5, 2.0),
        })
        self.threads = []

    def tearDown(self):
        for thread in self.threads:
            thread.join(2)
            self.assertFalse(thread.is_alive(), "Observer did not terminate")

    def start(self, reader):
        observation = VolumeRestoreObservation("Music", 80, 40, 100.0, reader)
        thread = self.observe(self.app, observation)
        if thread is not None:
            self.threads.append(thread)
        return thread

    def test_checkpoints_are_relative_to_restore_not_previous_read(self):
        read_times = []

        def read():
            read_times.append(self.clock.now)
            self.clock.now += 0.3
            return 80

        self.start(read).join(2)
        self.assertEqual(read_times, [100.5, 102.0])
        calls = self.app._log_startup_event.call_args_list
        self.assertEqual([call.kwargs["checkpoint_seconds"] for call in calls], [0.5, 2.0])
        self.assertTrue(all(call.kwargs["matches_original"] for call in calls))

    def test_late_reversion_and_manual_change_are_only_logged(self):
        reader = Mock(side_effect=[40, 63])
        self.start(reader).join(2)
        calls = self.app._log_startup_event.call_args_list
        self.assertEqual([call.kwargs["observed_volume"] for call in calls], [40, 63])
        for call in calls:
            self.assertEqual(call.kwargs["original_volume"], 80)
            self.assertEqual(call.kwargs["target_volume"], 40)
            self.assertFalse(call.kwargs["matches_original"])
        self.app._audio_ducker.assert_not_called()
        self.assertEqual(self.app._audio_ducker.mock_calls, [])

    def test_query_error_is_logged_and_second_checkpoint_still_runs(self):
        reader = Mock(side_effect=[RuntimeError("Music unavailable"), 80])
        self.start(reader).join(2)
        first, second = self.app._log_startup_event.call_args_list
        self.assertIsNone(first.kwargs["observed_volume"])
        self.assertIsNone(first.kwargs["matches_original"])
        self.assertEqual(first.kwargs["error"], "Music unavailable")
        self.assertTrue(second.kwargs["matches_original"])

    def test_slow_query_does_not_add_another_full_two_second_wait(self):
        def read():
            self.clock.now += 2.0
            return 80

        self.start(read).join(2)
        self.assertEqual(self.clock.sleeps, [0.5, 0.0])
        calls = self.app._log_startup_event.call_args_list
        self.assertEqual([call.kwargs["elapsed_ms"] for call in calls], [2500.0, 4500.0])

    def test_recording_and_shutdown_skip_observation_entirely(self):
        for flag in ("_recording", "_shutdown_requested"):
            with self.subTest(flag=flag):
                reader = Mock()
                setattr(self.app, flag, True)
                self.assertIsNone(self.start(reader))
                reader.assert_not_called()
                setattr(self.app, flag, False)

    def test_new_capture_or_generation_during_wait_cancels_queries(self):
        for field, value in (("_recording", True), ("_audio_duck_generation", 1), ("_shutdown_requested", True)):
            with self.subTest(field=field):
                self.app._recording = False
                self.app._shutdown_requested = False
                self.app._audio_duck_generation = 0
                self.clock.on_sleep = lambda: setattr(self.app, field, value)
                reader = Mock()
                thread = self.start(reader)
                thread.join(2)
                self.assertFalse(thread.is_alive())
                reader.assert_not_called()
                self.app._log_startup_event.assert_not_called()

    def test_new_capture_during_read_discards_stale_result(self):
        entered, release = threading.Event(), threading.Event()

        def read():
            entered.set()
            release.wait(2)
            return 40

        reader = Mock(side_effect=read)
        thread = self.start(reader)
        try:
            self.assertTrue(entered.wait(1))
            with self.app._audio_duck_lock:
                self.app._audio_duck_generation += 1
                self.app._recording = True
        finally:
            release.set()
            thread.join(2)
        reader.assert_called_once()
        self.app._log_startup_event.assert_not_called()

    def test_observation_does_not_wait_for_volume_io_lock(self):
        reader = Mock(return_value=80)
        with self.app._audio_duck_io_lock:
            thread = self.start(reader)
            thread.join(1)
            self.assertFalse(thread.is_alive(), "Observer waited for volume I/O lock")
        self.assertEqual(reader.call_count, 2)

    def test_blocked_observation_does_not_delay_restore_feedback_or_next_duck(self):
        entered, release, feedback = threading.Event(), threading.Event(), threading.Event()

        def read():
            entered.set()
            release.wait(2)
            return 40

        run = FakeRun(["80", "", "", "80", "80", ""])
        controller = VolumeController(run=run)
        controller.get_observation_reader = lambda: read

        def observe(observation):
            thread = self.observe(self.app, observation)
            self.threads.append(thread)

        ducker = AudioDucker(controller=controller, on_restore_verified=observe)
        self.app._audio_ducker = ducker
        self.assertTrue(ducker.begin(AUDIO_MODE_DUCK))
        restore = app_method("_restore_audio_duck_async", {"time": time, "threading": threading})
        thread = restore(self.app, on_restored=lambda _: feedback.set())
        try:
            self.assertTrue(entered.wait(1))
            self.assertTrue(feedback.wait(0.5), "Feedback waited for diagnostic read")
            thread.join(0.5)
            self.assertFalse(thread.is_alive())
            acquired = self.app._audio_duck_io_lock.acquire(blocking=False)
            self.assertTrue(acquired, "Observer blocked volume control")
            try:
                with self.app._audio_duck_lock:
                    self.app._audio_duck_generation += 1
                    self.app._recording = True
                self.assertTrue(ducker.begin(AUDIO_MODE_DUCK))
            finally:
                if acquired:
                    self.app._audio_duck_io_lock.release()
        finally:
            release.set()
            thread.join(2)

    def test_app_wires_observer_and_expected_offsets(self):
        tree = ast.parse((Path(__file__).resolve().parents[1] / "dictation_app.py").read_text())
        constructor = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                           and isinstance(node.func, ast.Name) and node.func.id == "AudioDucker")
        callback = next(kw.value for kw in constructor.keywords if kw.arg == "on_restore_verified")
        self.assertEqual(callback.attr, "_observe_audio_duck_restore_async")
        offsets = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == "AUDIO_DUCK_RESTORE_OBSERVATION_OFFSETS_SECONDS"
                               for target in node.targets))
        self.assertEqual(ast.literal_eval(offsets), (0.5, 2.0))


if __name__ == "__main__":
    unittest.main()
