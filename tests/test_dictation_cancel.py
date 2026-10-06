import threading
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock

from dictation_session import DictationSessionController
from tests import test_dictation_session
from tests.test_dictation_session import app_method


class DictationCancelTests(unittest.TestCase):
    def add_cancel_controls(self, app):
        app._dictation_control_lock = threading.RLock()
        app._shutdown_requested = False
        app._hold_timer = None
        app._dictation_capture_generation = 1
        app._cancel_dictation_capture_startup_watchdog = Mock()
        app._finish_active_dictation_capture_worker_async = Mock()
        app._restore_audio_duck_async = Mock()
        app._cancel_current_dictation = MethodType(app_method(
            "_cancel_current_dictation", {"DICTATION_CAPTURE_WORKER_ABORT_TIMEOUT_SECONDS": 0.35},
        ), app)

    def test_escape_cancels_recording_and_restores_audio_asynchronously(self):
        app = SimpleNamespace(_dictation_session=DictationSessionController(),
                              _dictation_feedback=Mock(), _log=Mock())
        self.add_cancel_controls(app)
        token = app._dictation_session.start_capture()
        app._recording = True
        self.assertTrue(app._cancel_current_dictation())
        self.assertFalse(app._dictation_session.is_current(token))
        self.assertFalse(app._recording)
        self.assertEqual(app._pending_state, "idle")
        app._restore_audio_duck_async.assert_called_once()
        app._finish_active_dictation_capture_worker_async.assert_called_once()

    def test_escape_cancels_hold_timer_without_starting_capture(self):
        app = SimpleNamespace(_dictation_session=DictationSessionController(),
                              _dictation_feedback=Mock(), _log=Mock())
        self.add_cancel_controls(app)
        hold = app._hold_timer = Mock()
        self.assertTrue(app._cancel_current_dictation())
        hold.cancel.assert_called_once()
        self.assertIsNone(app._cmd_down_time)

    def test_escape_during_asr_prevents_late_paste_and_preserves_new_session(self):
        entered, release = threading.Event(), threading.Event()

        def decode(request):
            entered.set()
            release.wait(2)
            return {"text": "Cancelled text.", "language": "en"}

        app, scope = test_dictation_session.DictationSessionTests()._processing_app(decode)
        self.add_cancel_controls(app)
        old = app._dictation_session.start_capture()
        errors = []

        def run():
            try:
                app_method("_transcribe", scope)(app, session_token=old)
            except Exception as exc:
                errors.append(exc)

        thread = threading.Thread(target=run)
        thread.start()
        try:
            self.assertTrue(entered.wait(1))
            self.assertTrue(app._cancel_current_dictation())
            new = app._dictation_session.start_capture()
            app._pending_state = "recording"
        finally:
            release.set()
            thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        app._insert.assert_not_called()
        self.assertTrue(app._dictation_session.is_current(new))
        self.assertEqual(app._pending_state, "recording")

    def test_repress_during_asr_discards_late_empty_result_and_hud(self):
        entered, release = threading.Event(), threading.Event()

        def decode(request):
            entered.set()
            release.wait(2)
            return {"text": "", "language": "en"}

        app, scope = test_dictation_session.DictationSessionTests()._processing_app(decode)
        self.add_cancel_controls(app)
        old = app._dictation_session.start_capture()
        failures = []

        def run():
            try:
                app_method("_transcribe", scope)(app, session_token=old)
            except Exception as exc:
                failures.append(exc)

        thread = threading.Thread(target=run)
        thread.start()
        try:
            self.assertTrue(entered.wait(1))
            self.assertTrue(app._cancel_current_dictation(reason="new recording"))
            new = app._dictation_session.start_capture()
            app._pending_state = "recording"
        finally:
            release.set()
            thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(failures, [])
        self.assertTrue(app._dictation_session.is_current(new))
        self.assertEqual(app._pending_state, "recording")
        app._insert.assert_not_called()
        app._dictation_feedback.show_unrecognized.assert_not_called()
        app._report_dictation_issue.assert_not_called()

    def test_idle_escape_and_other_keys_do_not_cancel(self):
        app = SimpleNamespace(_dictation_session=DictationSessionController())
        self.add_cancel_controls(app)
        self.assertFalse(app._cancel_current_dictation())
        self.assertFalse(app_method("_on_escape_key")(app, SimpleNamespace(keyCode=lambda: 36)))

    def test_escape_requests_asr_cancellation_asynchronously_for_only_the_old_request(self):
        threads = []
        cancel = Mock(return_value=True)
        scope = {"asr": SimpleNamespace(cancel_request=cancel),
                 "threading": SimpleNamespace(Thread=lambda **kwargs: threads.append(kwargs) or Mock())}
        app = SimpleNamespace(_active_dictation_asr_request=("old-token", "old-id"), _log=Mock())
        app_method("_cancel_pending_dictation_asr", scope)(app)
        cancel.assert_not_called()
        self.assertIsNone(app._active_dictation_asr_request)
        app._active_dictation_asr_request = ("new-token", "new-id")
        threads[0]["target"]()
        cancel.assert_called_once_with("old-id")
        self.assertEqual(app._active_dictation_asr_request[1], "new-id")

    def test_short_path_shows_processing_without_waiting_to_insert(self):
        states = []

        def decode(request):
            states.append(app._pending_state)
            return {"text": "Agreed.", "language": "en"}

        app, scope = test_dictation_session.DictationSessionTests()._processing_app(decode)
        scope["dictation_transcribe_profile"] = lambda duration: "short_fast"
        token = app._dictation_session.start_capture()
        app_method("_transcribe", scope)(app, session_token=token)
        self.assertEqual(states, ["processing"])
        app._dictation_feedback.show_processing.assert_called_once()
        app._insert.assert_called_once_with("Agreed.")
        scope["threading"].Timer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
