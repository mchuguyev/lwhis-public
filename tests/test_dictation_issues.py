import time
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock

from dictation_feedback import DictationFeedback, HUD_STATE_ERROR, hud_label_for_state
from tests import test_dictation_session
from tests.test_dictation_session import app_method


class DictationIssueTests(unittest.TestCase):
    def add_feedback(self, app, *, schedule=lambda callback: callback()):
        app._shutdown_requested = False
        app._recording = False
        app._processing = False
        app._last_issue = None
        app._issue_until = None
        app._dictation_capture_generation = 1
        app._last_dictation_text = ""
        app._copy_last_enabled = False
        app._dictation_feedback.show_error = Mock()
        app._report_dictation_issue = MethodType(app_method("_report_dictation_issue", {
            "time": time, "on_main_thread": schedule, "DICTATION_ERROR_HUD_SECONDS": 3,
        }), app)

    def test_failure_empty_result_and_failed_paste_never_report_done(self):
        cases = [
            (Mock(side_effect=RuntimeError("ASR unavailable")), True, "Transcription failed"),
            (Mock(return_value={"text": "", "language": "en"}), True, "No usable transcript"),
            (Mock(return_value={"text": "Saved words.", "language": "en"}), False, "Paste failed"),
        ]
        for decode, inserted, summary in cases:
            with self.subTest(summary=summary):
                app, scope = test_dictation_session.DictationSessionTests()._processing_app(decode)
                self.add_feedback(app)
                app._insert.return_value = inserted
                token = app._dictation_session.start_capture()
                app_method("_transcribe", scope)(app, session_token=token)
                self.assertEqual(app._pending_state, "error")
                self.assertEqual(app._last_issue[1], summary)
                self.assertEqual(app._dictation_session.state, "idle")
                self.assertFalse(app._dictation_feedback.hide_processing.call_args.kwargs["complete"])
                scope["threading"].Timer.assert_not_called()
                app._dictation_feedback.show_error.assert_called_once()

    def test_failed_fallback_paste_has_recovery_message(self):
        decode = Mock(side_effect=[{"text": "", "language": "en"},
                                   {"text": "Recovered words.", "language": "en"}])
        app, scope = test_dictation_session.DictationSessionTests()._processing_app(decode)
        scope["dictation_transcribe_profile"] = lambda _: "short_fast"
        app._insert.return_value = False
        self.add_feedback(app)
        token = app._dictation_session.start_capture()
        app_method("_transcribe", scope)(app, session_token=token)
        self.assertEqual(decode.call_count, 2)
        self.assertEqual(app._last_issue[1], "Paste failed")
        self.assertIn("Copy Last Dictation", app._last_issue[2])

    def test_microphone_fallback_records_issue_without_hiding_listening(self):
        app = SimpleNamespace(_dictation_feedback=Mock(), _log=Mock())
        self.add_feedback(app)
        app._recording = True
        app._pending_state = "recording"
        app._report_dictation_issue("Microphone changed", "Using default input", show_hud=False)
        self.assertEqual(app._last_issue[1], "Microphone changed")
        self.assertEqual(app._pending_state, "recording")
        app._dictation_feedback.show_error.assert_not_called()

    def test_queued_error_cannot_replace_new_capture(self):
        pending = []
        app = SimpleNamespace(_dictation_feedback=Mock(), _log=Mock())
        self.add_feedback(app, schedule=pending.append)
        app._report_dictation_issue("Old error", "Old detail")
        app._dictation_capture_generation += 1
        app._pending_state = "idle"
        pending[0]()
        app._dictation_feedback.show_error.assert_not_called()

    def test_expired_error_does_not_hide_new_recording_and_menu_keeps_details(self):
        app = SimpleNamespace(_dictation_feedback=Mock(), _log=Mock())
        self.add_feedback(app)
        app._report_dictation_issue("Input failed", "Check input")
        app._issue_until = 0
        app._recording = True
        app._pending_state = "recording"
        app._displayed_issue = None
        app._issue_menu = Mock()
        app._issue_detail_item = Mock()
        app._issue_copy_item = Mock()
        app._on_copy_issue_details = Mock()
        app._on_dictation_model_select = Mock()
        app._model_menu_items = [Mock()]
        app._model_menu_busy = None
        app_method("_poll_feedback_state", {"time": time})(app)
        app._dictation_feedback.hide_processing.assert_not_called()
        self.assertEqual(app._pending_state, "recording")
        self.assertEqual(app._issue_menu.title, "Last Issue: Input failed")
        app._model_menu_items[0].set_callback.assert_called_once_with(None)

    def test_model_change_during_capture_or_processing_is_ignored(self):
        for recording, processing in ((True, False), (False, True)):
            app = SimpleNamespace(_recording=recording, _processing=processing,
                                  _shutdown_requested=False, _dictation_model_key="turbo")
            app_method("_on_dictation_model_select")(app, SimpleNamespace(_lw_dictation_model_key="large-v3"))
            self.assertEqual(app._dictation_model_key, "turbo")

    def test_error_hud_expires_but_issue_remains_in_menu(self):
        app = SimpleNamespace(_dictation_feedback=Mock(), _log=Mock())
        self.add_feedback(app)
        app._report_dictation_issue("Transcription failed", "Try again")
        app._issue_until = 0
        app._displayed_issue = app._last_issue
        app._model_menu_items = []
        app._model_menu_busy = False
        app_method("_poll_feedback_state", {"time": time})(app)
        self.assertEqual(app._pending_state, "idle")
        self.assertEqual(app._last_issue[1], "Transcription failed")
        app._dictation_feedback.hide_processing.assert_called_once()

    def test_error_hud_has_a_dedicated_nonmodal_state(self):
        feedback = DictationFeedback()
        feedback._request_state = Mock()
        feedback.show_error()
        feedback._request_state.assert_called_once_with(HUD_STATE_ERROR)
        self.assertIn("menu", hud_label_for_state(HUD_STATE_ERROR))


if __name__ == "__main__":
    unittest.main()
