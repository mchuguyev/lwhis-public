import threading
import time
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock

from dictation_session import DictationSessionController
from tests.test_dictation_session import app_method


class DictationAudioConcurrencyTests(unittest.TestCase):
    def make_app(self, ducker):
        return SimpleNamespace(
            _audio_mode="duck", _audio_ducker=ducker,
            _audio_duck_lock=threading.Lock(), _audio_duck_io_lock=threading.Lock(),
            _audio_duck_generation=0, _recording=True,
            _dictation_input_is_blackhole=lambda **kwargs: False,
            _log_startup_event=Mock(),
        )

    def test_restore_can_be_scheduled_while_duck_io_is_blocked(self):
        entered, release, scheduled, completed = (threading.Event() for _ in range(4))

        def begin(_mode):
            entered.set()
            release.wait(2)
            return True

        ducker = SimpleNamespace(begin=begin, restore=Mock(return_value=True))
        app = self.make_app(ducker)
        scope = {"threading": threading, "time": time, "AUDIO_MODE_OFF": "off"}
        app_method("_begin_audio_duck_async", scope)(app)
        self.assertTrue(entered.wait(1))
        app._recording = False

        def schedule():
            app_method("_restore_audio_duck_async", scope)(
                app, on_restored=lambda restored: completed.set())
            scheduled.set()

        scheduler = threading.Thread(target=schedule)
        scheduler.start()
        try:
            self.assertTrue(scheduled.wait(0.5), "restore scheduling waited on volume I/O")
            self.assertFalse(completed.is_set())
        finally:
            release.set()
            scheduler.join(2)
        self.assertTrue(completed.wait(2))
        self.assertGreaterEqual(ducker.restore.call_count, 1)

    def test_old_restore_does_not_change_a_new_capture(self):
        ducker = SimpleNamespace(restore=Mock(return_value=True))
        app = self.make_app(ducker)
        scope = {"threading": threading, "time": time}
        with app._audio_duck_io_lock:
            thread = app_method("_restore_audio_duck_async", scope)(app)
            with app._audio_duck_lock:
                app._audio_duck_generation += 1
        thread.join(2)
        self.assertFalse(thread.is_alive())
        ducker.restore.assert_not_called()

    def test_failed_restore_retries_after_feedback_callback(self):
        events = []
        retried = threading.Event()

        def restore():
            events.append("restore")
            if events.count("restore") == 1:
                return False
            retried.set()
            return True

        ducker = SimpleNamespace(restore=restore, has_pending_restore=True)
        app = self.make_app(ducker)
        app._recording = False
        scope = {
            "threading": threading, "time": time,
            "AUDIO_DUCK_RESTORE_RETRY_DELAYS_SECONDS": (0,),
        }
        app._retry_audio_duck_restore_async = MethodType(
            app_method("_retry_audio_duck_restore_async", scope), app
        )
        thread = app_method("_restore_audio_duck_async", scope)(
            app, on_restored=lambda restored: events.append(("callback", restored))
        )
        thread.join(2)
        self.assertTrue(retried.wait(2))
        self.assertEqual(events, ["restore", ("callback", False), "restore"])

    def test_restore_retry_stops_when_new_capture_starts(self):
        ducker = SimpleNamespace(restore=Mock(return_value=True), has_pending_restore=True)
        app = self.make_app(ducker)
        app._recording = False
        scope = {
            "threading": threading, "time": time,
            "AUDIO_DUCK_RESTORE_RETRY_DELAYS_SECONDS": (0,),
        }
        with app._audio_duck_io_lock:
            thread = app_method("_retry_audio_duck_restore_async", scope)(app, 0)
            with app._audio_duck_lock:
                app._audio_duck_generation += 1
            app._recording = True
        thread.join(2)
        self.assertFalse(thread.is_alive())
        ducker.restore.assert_not_called()


class DictationShutdownTests(unittest.TestCase):
    def make_app(self, worker=None):
        self.events = []
        self.main_callbacks = []
        self.timers = []

        def timer(_delay, callback):
            self.timers.append(callback)
            return SimpleNamespace(start=lambda: None)

        scope = {
            "threading": SimpleNamespace(Thread=threading.Thread, Timer=timer),
            "on_main_thread": self.main_callbacks.append,
            "DICTATION_CAPTURE_STARTUP_TIMEOUT_SECONDS": 0.2,
            "DICTATION_CAPTURE_WORKER_STOP_TIMEOUT_SECONDS": 0.1,
            "DICTATION_CAPTURE_WORKER_TERMINATE_TIMEOUT_SECONDS": 0.1,
            "RESTART_QUIT_DELAY_SECONDS": 1.0,
            "RESTART_MARKER_FILE": "unused",
            "write_restart_marker": lambda _: self.events.append("marker"),
            "rumps": SimpleNamespace(quit_application=lambda: self.events.append("quit")),
        }
        app = SimpleNamespace(
            _shutdown_requested=False, _restart_requested=False,
            _dictation_control_lock=threading.RLock(),
            _dictation_session=DictationSessionController(),
            _processing=True, _recording=True, _startup_loading=True,
            _dictation_warmup_generation=1, _dictation_capture_generation=1,
            _hold_timer=Mock(), _cancel_dictation_capture_startup_watchdog=Mock(),
            _dictation_feedback=Mock(), _dictation_thread=None, _log=Mock(),
            _report_dictation_issue=Mock(),
            _last_dictation_store=SimpleNamespace(flush=Mock(return_value=True)),
            _dictation_history=SimpleNamespace(flush=Mock(return_value=True)),
            _recent_dictation_store=SimpleNamespace(flush=Mock(return_value=True)),
            _active_dictation_capture_worker=lambda: worker,
            _finish_active_dictation_capture_worker_async=Mock(),
            _finish_dictation_capture_worker_async=Mock(),
            _restore_audio_duck=lambda: self.events.append("restore"),
            _release_app_locks=lambda: self.events.append("unlock"),
            _schedule_relaunch=lambda: self.events.append("relaunch"),
        )
        for name in ("_shutdown_application", "_finish_shutdown", "_restart_application",
                     "_quit_after_restart", "_maybe_start", "_start_dictation_capture_if_ready",
                     "_start_model_warmup", "_on_quit"):
            setattr(app, name, MethodType(app_method(name, scope), app))
        return app

    def complete_shutdown(self, app):
        app._shutdown_thread.join(2)
        self.assertFalse(app._shutdown_thread.is_alive())
        self.assertEqual(len(self.main_callbacks), 1)
        self.main_callbacks.pop(0)()

    def test_menu_quit_invalidates_capture_and_cleans_before_terminating(self):
        app = self.make_app()
        old = app._dictation_session.start_capture()
        app._on_quit(None)
        self.assertTrue(app._shutdown_requested)
        self.assertFalse(app._dictation_session.is_current(old))
        self.assertFalse(app._recording)
        self.assertIsNone(app._dictation_session.start_capture())
        app._maybe_start()
        app._start_model_warmup("ignored during shutdown")
        self.assertEqual(app._dictation_warmup_generation, 2)
        self.assertFalse(app._restart_application("duplicate"))
        self.complete_shutdown(app)
        self.assertEqual(self.events, ["restore", "unlock", "quit"])

    def test_restart_waits_for_existing_worker_finish_before_relaunch(self):
        entered, release = threading.Event(), threading.Event()

        def wait_finished(_timeout):
            entered.set()
            return release.wait(2)

        worker = SimpleNamespace(wait_finished=wait_finished, is_alive=lambda: False)
        app = self.make_app(worker)
        self.assertTrue(app._restart_application("test"))
        try:
            self.assertTrue(entered.wait(1))
            self.assertEqual(self.events, [])
            self.assertEqual(self.main_callbacks, [])
        finally:
            release.set()
        self.complete_shutdown(app)
        self.assertEqual(self.events, ["restore", "marker", "relaunch"])
        self.assertEqual(len(self.timers), 1)
        self.timers[0]()
        self.main_callbacks.pop(0)()
        self.assertEqual(self.events[-2:], ["unlock", "quit"])

    def test_late_worker_is_collected_after_capture_thread_unwinds(self):
        app = self.make_app()
        worker = SimpleNamespace(wait_finished=Mock(return_value=True), is_alive=lambda: False)
        active = []

        def join(**kwargs):
            active.append(worker)

        app._dictation_thread = SimpleNamespace(is_alive=Mock(side_effect=[True, False]), join=join)
        app._active_dictation_capture_worker = lambda: active[0] if active else None
        app._on_quit(None)
        self.complete_shutdown(app)
        worker.wait_finished.assert_called_once()
        self.assertEqual(self.events, ["restore", "unlock", "quit"])

    def test_unstopped_worker_aborts_quit_but_restores_audio(self):
        worker = SimpleNamespace(wait_finished=lambda _: True, is_alive=lambda: True)
        app = self.make_app(worker)
        app._on_quit(None)
        self.complete_shutdown(app)
        self.assertEqual(self.events, ["restore"])
        self.assertFalse(app._shutdown_requested)
        self.assertEqual(app._dictation_session.state, "idle")

    def test_relaunch_failure_keeps_app_usable_and_does_not_quit(self):
        app = self.make_app()
        app._schedule_relaunch = Mock(side_effect=OSError("cannot launch"))
        app._restart_application("test")
        self.complete_shutdown(app)
        self.assertEqual(self.events, ["restore", "marker"])
        self.assertFalse(app._shutdown_requested)
        self.assertFalse(app._restart_requested)
        self.assertEqual(app._dictation_session.state, "idle")
        self.assertEqual(self.timers, [])

    def test_quit_waits_for_last_dictation_save_before_exiting(self):
        app = self.make_app()
        app._last_dictation_store.flush.side_effect = lambda **_: self.events.append("saved") or True
        app._on_quit(None)
        self.complete_shutdown(app)
        self.assertEqual(self.events, ["restore", "saved", "unlock", "quit"])

    def test_unfinished_last_dictation_save_aborts_quit(self):
        app = self.make_app()
        app._last_dictation_store.flush.return_value = False
        app._on_quit(None)
        self.complete_shutdown(app)
        self.assertEqual(self.events, ["restore"])
        self.assertFalse(app._shutdown_requested)
        app._report_dictation_issue.assert_called_once_with(
            "Could not exit", "Last Dictation is still saving; retry shutdown",
        )

    def test_unfinished_diagnostic_save_does_not_abort_quit(self):
        app = self.make_app()
        app._recent_dictation_store.flush.return_value = False
        app._on_quit(None)
        self.complete_shutdown(app)
        self.assertEqual(self.events, ["restore", "unlock", "quit"])
        self.assertTrue(any(
            "recent diagnostic save still pending" in call.args[0]
            for call in app._log.call_args_list
        ))

    def test_quit_flushes_text_history_and_waits_if_save_is_pending(self):
        app = self.make_app()
        app._dictation_history.flush.return_value = False
        app._on_quit(None)
        self.complete_shutdown(app)
        app._dictation_history.flush.assert_called_once_with(timeout_seconds=3.0)
        self.assertNotIn("quit", self.events)
        self.assertFalse(app._shutdown_requested)
        app._report_dictation_issue.assert_called_once_with(
            "Could not exit", "Dictation history is still saving; retry shutdown",
        )


if __name__ == "__main__":
    unittest.main()
