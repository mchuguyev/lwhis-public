import time
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock

from tests import test_dictation_session
from tests.test_dictation_session import app_method
from dictation_history import history_item_title


class LastDictationWiringTests(unittest.TestCase):
    def test_copy_uses_paste_cue_and_silent_notification_only_after_success(self):
        clipboard = Mock(return_value=True)
        cue = Mock()
        notification = Mock()
        app = SimpleNamespace(
            _last_dictation_text="Recognized words.", _log=Mock(),
            _app_mode=SimpleNamespace(app_name="LWhis Dictation"),
        )
        scope = {
            "copy_text_to_clipboard": clipboard,
            "play_audio_cue_async": cue,
            "AUDIO_CUE_TEXT_PASTED": "text_pasted",
            "rumps": SimpleNamespace(notification=notification),
            "copied_dictation_notification_message": lambda text: f"Copied text:\n{text}",
        }
        app._copy_dictation_text = MethodType(app_method("_copy_dictation_text", scope), app)
        copy_last = app_method("_on_copy_last_dictation")

        copy_last(app, None)
        clipboard.assert_called_once_with("Recognized words.", log=app._log)
        cue.assert_called_once_with("text_pasted")
        notification.assert_called_once_with(
            "LWhis Dictation", "Dictation copied", "Copied text:\nRecognized words.", sound=False,
        )

        clipboard.reset_mock(return_value=True)
        clipboard.return_value = False
        cue.reset_mock()
        notification.reset_mock()
        copy_last(app, None)
        cue.assert_not_called()
        notification.assert_not_called()

    def test_save_runs_after_paste_and_preserves_text_when_paste_fails(self):
        for inserted in (True, False):
            with self.subTest(inserted=inserted):
                app, scope = test_dictation_session.DictationSessionTests()._processing_app(
                    lambda _: {"text": "Recognized words.", "language": "en"},
                )
                events = []
                app._insert = Mock(side_effect=lambda _: events.append("paste") or inserted)
                app._save_last_dictation = Mock(side_effect=lambda **_: events.append("save"))
                token = app._dictation_session.start_capture()
                app_method("_transcribe", scope)(app, session_token=token)
                self.assertEqual(events, ["paste", "save"])
                saved = app._save_last_dictation.call_args.kwargs
                self.assertEqual(saved["text"], "Recognized words.")
                self.assertEqual(saved["kept"], inserted)

    def test_asr_failure_saves_audio_without_reusing_previous_text(self):
        app, scope = test_dictation_session.DictationSessionTests()._processing_app(
            Mock(side_effect=RuntimeError("ASR unavailable")),
        )
        token = app._dictation_session.start_capture()
        app_method("_transcribe", scope)(app, session_token=token)
        saved = app._save_last_dictation.call_args.kwargs
        self.assertEqual(saved["text"], "")
        self.assertGreater(len(saved["audio"]), 0)
        self.assertIn("ASR unavailable", saved["error"])

    def test_silent_capture_does_not_replace_last_dictation(self):
        app, scope = test_dictation_session.DictationSessionTests()._processing_app(Mock())
        app._frames = [scope["np"].zeros((16000, 1), dtype="float32")]
        token = app._dictation_session.start_capture()
        app_method("_transcribe", scope)(app, session_token=token)
        app._save_last_dictation.assert_not_called()

    def save_last(self, app):
        app_method("_save_last_dictation", {"SAMPLE_RATE": 16000})(
            app, audio=[0.1] * 16000, asr_audio_metrics={}, audio_trim={},
            transcribe_kwargs={}, result={}, raw_text="Raw", text="Final",
            transcript_cleanup={}, glossary_corrections={}, kept=True, error=None,
            decode_label="test", language_mode="en", model_key="turbo", fallback_metadata={},
        )

    def test_normal_save_skips_debug_work_and_schedules_without_flushing(self):
        app = SimpleNamespace(
            _dictation_debug_capture=False, _last_dictation_store=Mock(),
            _last_dictation_debug_metadata=Mock(), _log=Mock(), _report_dictation_issue=Mock(),
        )
        self.save_last(app)
        self.assertEqual(app._last_dictation_text, "Final")
        app._last_dictation_debug_metadata.assert_not_called()
        app._last_dictation_store.flush.assert_not_called()
        metadata = app._last_dictation_store.save_async.call_args.kwargs["metadata"]
        self.assertEqual(set(metadata), {
            "model_key", "language_mode", "duration_seconds", "kept_result", "error",
        })

    def test_debug_metadata_failure_does_not_prevent_recovery_record(self):
        app = SimpleNamespace(
            _dictation_debug_capture=True, _last_dictation_store=Mock(),
            _last_dictation_debug_metadata=Mock(side_effect=RuntimeError("backend metadata failed")),
            _log=Mock(), _report_dictation_issue=Mock(),
        )
        self.save_last(app)
        app._last_dictation_store.save_async.assert_called_once()
        app._report_dictation_issue.assert_not_called()

    def test_cannot_schedule_save_keeps_in_memory_text_and_reports_menu_issue(self):
        app = SimpleNamespace(
            _dictation_debug_capture=False,
            _last_dictation_store=SimpleNamespace(save_async=Mock(side_effect=RuntimeError("closed"))),
            _log=Mock(), _report_dictation_issue=Mock(),
        )
        self.save_last(app)
        self.assertEqual(app._last_dictation_text, "Final")
        app._report_dictation_issue.assert_called_once_with("Last Dictation not saved", "closed", show_hud=False)


class MenuItem:
    def __init__(self, title, callback=None):
        self.title = title
        self.callback = callback
        self.children = []
        self.enabled = True
        self._menuitem = self

    def add(self, item):
        self.children.append(item)

    def set_callback(self, callback):
        self.callback = callback

    def clear(self):
        self.children.clear()

    def setEnabled_(self, enabled):
        self.enabled = bool(enabled)

    def setToolTip_(self, text):
        self.tooltip = text


class DictationMenuLayoutTests(unittest.TestCase):
    def make_app(self, text):
        scope = {
            "rumps": SimpleNamespace(MenuItem=MenuItem, separator=None),
            "AUDIO_MODES": ["duck"], "AUDIO_MODE_LABELS": {"duck": "Duck"},
            "dictation_model_label": lambda _: "Turbo", "DICTATION_MODEL_CHOICES": ["turbo"],
            "history_item_title": history_item_title,
        }
        app = SimpleNamespace(
            _last_dictation_text=text, _dictation_input_name=lambda _: "Default",
            _processed_requests_total=2275,
            _audio_mode="duck", _dictation_input_index=None, _dictation_model_key="turbo",
            _dictation_debug_capture=False,
            _last_issue=None,
            _dictation_history=SimpleNamespace(snapshot=lambda: ()),
            _recording=False, _processing=False, _shutdown_requested=False,
            _last_dictation_store=SimpleNamespace(path=SimpleNamespace(is_file=lambda: False)),
            _make_readiness_menu=lambda: MenuItem("Readiness"), _refresh_readiness_menu=Mock(),
        )
        for name in ("_on_copy_last_dictation", "_on_shortcuts_help", "_on_paste_permission",
                     "_on_restart", "_on_quit", "_on_audio_mode_select", "_on_dictation_debug_toggle",
                     "_on_dictation_debug_reveal", "_on_dictation_input_select", "_on_dictation_model_select",
                     "_on_copy_issue_details"):
            setattr(app, name, Mock())
        app._on_retry_last_dictation = Mock()
        for name in ("_processed_requests_title", "_make_menu_items", "_make_submenu", "_make_dictation_menu",
                     "_make_model_submenu", "_make_input_submenu", "_make_issue_menu", "_refresh_issue_menu",
                     "_make_history_menu", "_refresh_history_menu",
                     "_refresh_retry_last_item"):
            setattr(app, name, MethodType(app_method(name, scope), app))
        return app

    def test_copy_and_read_only_count_share_top_group_above_settings(self):
        app = self.make_app("Restored text")
        items = app._make_menu_items(devices=[])
        index = items.index(app._copy_last_item)
        self.assertEqual(index, 0)
        self.assertIs(items[index + 1], app._processed_requests_item)
        self.assertEqual(items[index + 1].title, "Dictations pasted: 2,275")
        self.assertFalse(items[index + 1].enabled)
        self.assertEqual(items[index + 2].title, "Last Dictations")
        self.assertIsNone(items[index + 3])
        self.assertTrue(items[index + 4].title.endswith("Settings"))
        self.assertTrue(any("Model:" in item.title for item in items[index + 4].children if item))
        self.assertIs(app._copy_last_item.callback, app._on_copy_last_dictation)

    def test_processed_request_count_updates_without_rebuilding_menu(self):
        app = self.make_app("Restored text")
        app._make_menu_items(devices=[])
        item = app._processed_requests_item
        app._processed_requests_total = 2276
        app._issue_until = None
        app_method("_poll_feedback_state", {"time": time})(app)
        self.assertIs(app._processed_requests_item, item)
        self.assertEqual(item.title, "Dictations pasted: 2,276")
        self.assertFalse(item.enabled)

    def test_settings_group_input_last_dictation_and_diagnostics(self):
        app = self.make_app("")
        items = app._make_menu_items(devices=[])
        settings = next(item for item in items if item and item.title == "⚙️ Settings")
        titles = [item.title if item else None for item in settings.children]
        self.assertEqual(titles, [
            "Input: Default", "🧠 Model: Turbo", "Audio During Dictation",
            "  Keep 5 Diagnostic Recordings", None,
            "Reveal Last Dictation", "Retry Last Dictation", None,
            "Readiness", "Last Issue", "🔐 Accessibility Permission",
        ])
        self.assertEqual(settings.children[0].children[0].title, "✓ Default")
        self.assertIn(app._issue_menu, settings.children)
        self.assertFalse(app._issue_menu.enabled)
        self.assertEqual(app._issue_menu.children, [])

    def test_permission_is_in_settings_and_restart_has_its_own_group(self):
        app = self.make_app("Restored text")
        items = app._make_menu_items(devices=[])
        settings = next(item for item in items if item and item.title == "⚙️ Settings")
        permission = next(
            item for item in settings.children
            if item and item.title == "🔐 Accessibility Permission"
        )
        self.assertIs(settings.children[settings.children.index(permission) - 1], app._issue_menu)
        self.assertNotIn(permission, items)
        restart = next(item for item in items if item and item.title == "↻ Restart")
        self.assertIsNone(items[items.index(restart) - 1])
        self.assertEqual(items[items.index(restart) + 1].title, "⏻ Quit")

    def test_copy_is_disabled_when_no_text_and_enabled_after_dictation(self):
        app = self.make_app("")
        app._make_menu_items(devices=[])
        self.assertIsNone(app._copy_last_item.callback)
        app._last_dictation_text = "New text"
        app._issue_until = None
        app._last_issue = None
        app._recording = app._processing = app._shutdown_requested = False
        app_method("_poll_feedback_state", {"time": time})(app)
        self.assertIs(app._copy_last_item.callback, app._on_copy_last_dictation)

    def test_last_issue_is_nested_and_enabled_with_full_wrapped_detail(self):
        app = self.make_app("")
        detail = "A diagnostic explanation. " * 10 + "Check the microphone connection."
        app._last_issue = ("12:34:56", "Microphone unavailable", detail)
        items = app._make_menu_items(devices=[])
        settings = next(item for item in items if item and item.title == "⚙️ Settings")
        self.assertIn(app._issue_menu, settings.children)
        self.assertNotIn(app._issue_menu, items)
        self.assertTrue(app._issue_menu.enabled)
        self.assertEqual(app._issue_menu.title, "Last Issue: Microphone unavailable")
        lines = [item.title for item in app._issue_menu.children if item]
        self.assertIn("Check the microphone connection.", " ".join(lines))
        self.assertEqual(app._issue_menu.children[-1].callback, app._on_copy_issue_details)
        app._make_menu_items(devices=[])
        self.assertTrue(app._issue_menu.enabled)
        app._last_issue = None
        app._refresh_issue_menu()
        self.assertFalse(app._issue_menu.enabled)
        self.assertEqual(app._issue_menu.children, [])


if __name__ == "__main__":
    unittest.main()
