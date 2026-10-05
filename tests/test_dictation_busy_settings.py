import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from dictation_session import DictationSessionController
from tests.test_dictation_session import app_method


class DictationBusySettingsTests(unittest.TestCase):
    def test_press_while_processing_is_ignored_without_a_delayed_capture(self):
        for processing_flag in (False, True):
            session = DictationSessionController()
            token = session.start_capture()
            session.begin_processing(token)
            app = SimpleNamespace(_shutdown_requested=False, _processing=processing_flag,
                                  _dictation_session=session, _cmd_down_time=None, _log=Mock(),
                                  _on_escape_key=Mock(), _maybe_start=Mock())
            monitors = []
            event_api = SimpleNamespace(
                addGlobalMonitorForEventsMatchingMask_handler_=lambda mask, handler: monitors.append(handler),
                addLocalMonitorForEventsMatchingMask_handler_=Mock())
            timer = Mock()
            scope = {"threading": SimpleNamespace(Timer=timer),
                     "OPTION_KEY_CODES": (58, 61), "RIGHT_COMMAND_KEY_CODE": 54,
                     "restart_modifier_hotkey_pressed": lambda *args, **kwargs: False}
            with patch.dict(sys.modules, {"AppKit": SimpleNamespace(NSEvent=event_api)}):
                app_method("_setup_key_monitor", scope)(app)
            monitors[0](SimpleNamespace(keyCode=lambda: 54, modifierFlags=lambda: 1 << 20))
            self.assertIsNone(app._cmd_down_time)
            timer.assert_not_called()
            app._maybe_start.assert_not_called()
            self.assertEqual(session.current, token)

    def test_failed_settings_write_keeps_session_choices_and_reports_nonmodal_issue(self):
        save = Mock(side_effect=OSError("disk full"))
        app = SimpleNamespace(_settings={}, _dictation_input_index=None, _dictation_model_key="turbo",
                              _audio_mode="off", _dictation_debug_capture=False,
                              _dictation_processing_stats={}, _prompt_glossary_terms=(),
                              _log=Mock(), _report_dictation_issue=Mock())
        scope = {"save_app_settings": save, "APP_SETTINGS_DIR": "/tmp/settings",
                 "DICTATION_DEBUG_SETTINGS_KEY": "debug", "DICTATION_DEBUG_USER_SET_SETTINGS_KEY": "debug_user",
                 "dictation_processing_stats_to_settings": lambda stats: {}}
        app_method("_save_settings", scope)(app)
        self.assertEqual(app._settings["dictation_model_key"], "turbo")
        self.assertEqual(app._report_dictation_issue.call_args.args[0], "Settings not saved")
        self.assertIn("disk full", app._report_dictation_issue.call_args.args[1])
        self.assertFalse(app._report_dictation_issue.call_args.kwargs["show_hud"])
        app._log.assert_called_once()
