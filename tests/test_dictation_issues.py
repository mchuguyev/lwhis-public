import time
from pathlib import Path
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock

from dictation_feedback import DictationFeedback, HUD_STATE_ERROR, hud_label_for_state
from tests import test_dictation_session
from tests.test_dictation_session import app_method
from tests.test_last_dictation_wiring import MenuItem
from dictation_issues import issue_hud_message, issue_menu_lines, unrecognized_dictation_detail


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
        app._processed_requests_total = 0
        app._processed_requests_displayed = 0
        app._processed_requests_item = Mock()
        app._dictation_feedback.show_error = Mock()
        app._refresh_readiness_menu = Mock()
        app._refresh_history_menu = Mock()
        app._issue_menu = MenuItem("Last Issue")
        app._displayed_issue = None
        app._on_copy_issue_details = Mock()
        app._refresh_issue_menu = MethodType(app_method("_refresh_issue_menu", {
            "rumps": SimpleNamespace(MenuItem=MenuItem, separator=None),
        }), app)
        app._report_dictation_issue = MethodType(app_method("_report_dictation_issue", {
            "time": time, "on_main_thread": schedule, "DICTATION_ERROR_HUD_SECONDS": 8.0 / 3.0,
        }), app)

    def test_technical_failures_never_report_done(self):
        cases = [
            (Mock(side_effect=RuntimeError("ASR unavailable")), True, "Transcription failed"),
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

    def test_empty_asr_result_is_neutral_and_preserves_retry_audio(self):
        decode = Mock(return_value={"text": "", "language": "en"})
        app, scope = test_dictation_session.DictationSessionTests()._processing_app(decode)
        self.add_feedback(app)
        token = app._dictation_session.start_capture()
        app_method("_transcribe", scope)(app, session_token=token)
        self.assertEqual(app._pending_state, "idle")
        self.assertEqual(app._dictation_session.state, "idle")
        self.assertIsNone(app._last_issue)
        app._dictation_feedback.show_unrecognized.assert_called_once()
        app._dictation_feedback.show_error.assert_not_called()
        app._save_last_dictation.assert_called_once()
        self.assertFalse(app._save_last_dictation.call_args.kwargs["kept"])

    def test_long_empty_asr_result_adds_last_issue_without_red_hud(self):
        decode = Mock(return_value={"text": "", "segments": [], "language": "ru"})
        app, scope = test_dictation_session.DictationSessionTests().long_app(decode)
        self.add_feedback(app)
        token = app._dictation_session.start_capture()
        app_method("_transcribe", scope)(app, session_token=token)
        self.assertEqual(decode.call_count, 2)
        self.assertEqual(app._last_issue[1], "No transcript returned")
        self.assertEqual(app._issue_menu.title, "Last Issue: No transcript returned")
        self.assertEqual(app._pending_state, "idle")
        app._dictation_feedback.show_error.assert_not_called()
        app._dictation_feedback.show_unrecognized.assert_called_once_with(auto_hide_seconds=2.0)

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
        self.assertEqual(app._issue_menu.title, "Last Issue: Old error")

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

    def test_error_hud_is_configured_for_two_thirds_of_four_seconds(self):
        source = (Path(__file__).resolve().parents[1] / "dictation_app.py").read_text()
        self.assertIn("DICTATION_ERROR_HUD_SECONDS = 8.0 / 3.0", source)

    def test_error_hud_has_a_dedicated_nonmodal_state(self):
        feedback = DictationFeedback()
        feedback._request_state = Mock()
        feedback.show_error("No words recognized", "Please repeat the phrase.")
        feedback._request_state.assert_called_once_with(
            HUD_STATE_ERROR, error_title="No words recognized", error_detail="Please repeat the phrase.")
        self.assertNotIn("see menu", hud_label_for_state(HUD_STATE_ERROR))

    def test_issue_updates_menu_immediately_and_passes_meaningful_hud_text(self):
        app = SimpleNamespace(_dictation_feedback=Mock(), _log=Mock())
        self.add_feedback(app)
        before = time.monotonic()
        app._report_dictation_issue("Paste failed", "Use Copy Last Dictation, then paste manually.")
        self.assertEqual(app._issue_menu.title, "Last Issue: Text could not be pasted")
        app._dictation_feedback.show_error.assert_called_once_with(*issue_hud_message("Paste failed", ""))
        self.assertGreaterEqual(app._issue_until - before, 8.0 / 3.0)
        self.assertLessEqual(app._issue_until - time.monotonic(), 8.0 / 3.0)

    def test_no_speech_error_keeps_one_line_of_actionable_detail(self):
        self.assertEqual(
            issue_hud_message("No speech detected", "Try again closer to the microphone."),
            ("No speech detected", "Speak closer or check Settings > Input."),
        )

    def test_copy_issue_keeps_the_entire_message_even_if_menu_preview_is_bounded(self):
        detail = "Detailed failure information. " * 100
        copy = Mock()
        app = SimpleNamespace(_last_issue=("12:00:00", "Failure", detail), _log=Mock())
        app_method("_on_copy_issue_details", {"copy_text_to_clipboard": copy})(app, None)
        self.assertEqual(copy.call_args.args[0], "12:00:00\nFailure\n" + detail)
        self.assertEqual(len(issue_menu_lines(detail)), 9)
        self.assertIn("Copy Issue Details", issue_menu_lines(detail)[-1])

    def test_empty_result_diagnostic_does_not_claim_a_specific_filter_failure(self):
        detail = unrecognized_dictation_detail({"language": "en"}, ".", audio_duration=.75, fallback_ran=True)
        self.assertEqual(issue_hud_message("No usable transcript", detail)[0], "No words recognized")
        self.assertIn("0.75s", detail)
        self.assertIn("Quality retry: completed", detail)
        detail = unrecognized_dictation_detail({}, "Some words", audio_duration=2, fallback_ran=False)
        self.assertIn("failed the reliability checks", detail)
        self.assertNotIn("microphone", detail.lower())
        removed = unrecognized_dictation_detail({"text": "Unsupported words"}, "", audio_duration=2, fallback_ran=False)
        self.assertIn("failed the reliability checks", removed)
        self.assertNotIn("returned no words", removed)

    def test_transport_errors_have_specific_actions_and_unknown_errors_keep_their_detail(self):
        cases = [("ASR server HTTP 503", "ASR queue is full"),
                 ("ASR server HTTP 504", "ASR wait timed out"),
                 ("ASR server unavailable: connection refused", "ASR server unavailable"),
                 ("Decoder failed unexpectedly", "Transcription failed")]
        for detail, title in cases:
            self.assertEqual(issue_hud_message("Transcription failed", detail)[0], title)
        self.assertEqual(issue_hud_message("Transcription failed", "Decoder failed unexpectedly")[1],
                         "Decoder failed unexpectedly")

    def test_server_reason_is_visible_and_generic_503_is_not_misreported_as_queue_full(self):
        title, detail = issue_hud_message("Transcription failed", "ASR server HTTP 500: Model is unavailable")
        self.assertEqual(title, "ASR could not transcribe")
        self.assertEqual(detail, "Model is unavailable")
        self.assertEqual(issue_hud_message("Transcription failed",
                                          "ASR server HTTP 503: Backend unavailable")[1], "Backend unavailable")
        self.assertEqual(issue_hud_message("Transcription failed",
                                          "ASR server HTTP 503: ASR request queue is full")[0], "ASR queue is full")


if __name__ == "__main__":
    unittest.main()
