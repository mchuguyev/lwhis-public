import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from dictation_session import DictationSessionController
from tests.test_dictation_session import app_method


class DictationBusySettingsTests(unittest.TestCase):
    def test_global_escape_monitor_never_returns_a_value(self):
        app = SimpleNamespace(_on_escape_key=Mock(return_value=True))
        monitors = []
        event_api = SimpleNamespace(
            addGlobalMonitorForEventsMatchingMask_handler_=lambda mask, handler: monitors.append(handler),
            addLocalMonitorForEventsMatchingMask_handler_=Mock(),
        )
        with patch.dict(sys.modules, {"AppKit": SimpleNamespace(NSEvent=event_api)}):
            app_method("_setup_key_monitor", {
                "OPTION_KEY_CODES": (58, 61), "RIGHT_COMMAND_KEY_CODE": 54,
            })(app)
        event = SimpleNamespace(keyCode=lambda: 53)
        self.assertIsNone(monitors[1](event))
        app._on_escape_key.assert_called_once_with(event)

    def test_press_while_processing_cancels_old_session_and_schedules_capture(self):
        for processing_flag in (False, True):
            session = DictationSessionController()
            token = session.start_capture()
            session.begin_processing(token)
            def cancel(*, reason):
                self.assertEqual(reason, "new recording")
                session.invalidate()
                app._processing = False
                return True

            app = SimpleNamespace(_shutdown_requested=False, _processing=processing_flag,
                                  _dictation_session=session, _cmd_down_time=None, _log=Mock(),
                                  _on_escape_key=Mock(), _maybe_start=Mock(),
                                  _cancel_current_dictation=Mock(side_effect=cancel),
                                  _dictation_capture_thread_active=Mock(return_value=False),
                                  _dictation_capture_worker_active=Mock(return_value=True),
                                  _dictation_thread=None, _log_startup_event=Mock())
            monitors = []
            event_api = SimpleNamespace(
                addGlobalMonitorForEventsMatchingMask_handler_=lambda mask, handler: monitors.append(handler),
                addLocalMonitorForEventsMatchingMask_handler_=Mock())
            timer = Mock()
            scope = {"threading": SimpleNamespace(Timer=timer), "time": time,
                     "OPTION_KEY_CODES": (58, 61), "RIGHT_COMMAND_KEY_CODE": 54,
                     "HOLD_THRESHOLD": 0.12, "DICTATION_SHORT_HOLD_CANCEL_SECONDS": 0.08,
                     "restart_modifier_hotkey_pressed": lambda *args, **kwargs: False}
            with patch.dict(sys.modules, {"AppKit": SimpleNamespace(NSEvent=event_api)}):
                app_method("_setup_key_monitor", scope)(app)
            monitors[0](SimpleNamespace(keyCode=lambda: 54, modifierFlags=lambda: 1 << 20))
            self.assertIsNotNone(app._cmd_down_time)
            app._cancel_current_dictation.assert_called_once_with(reason="new recording")
            timer.assert_called_once_with(0.12, app._maybe_start)
            timer.return_value.start.assert_called_once()
            app._maybe_start.assert_not_called()
            self.assertFalse(session.is_current(token))

    def test_replacement_capture_retries_while_old_worker_is_closing(self):
        timer = Mock()
        app = SimpleNamespace(
            _shutdown_requested=False, _processing=False, _cmd_down_time=1.0,
            _dictation_capture_thread_active=Mock(return_value=False),
            _dictation_capture_worker_active=Mock(return_value=True),
            _finish_active_dictation_capture_worker_async=Mock(), _maybe_start=Mock(),
            _log=Mock(),
        )
        scope = {
            "threading": SimpleNamespace(Timer=timer),
            "DICTATION_CAPTURE_WORKER_ABORT_TIMEOUT_SECONDS": 0.35,
        }
        app_method("_start_dictation_capture_if_ready", scope)(app)
        timer.assert_called_once_with(0.05, app._maybe_start)
        timer.return_value.start.assert_called_once()
        self.assertTrue(timer.return_value.daemon)
        app._finish_active_dictation_capture_worker_async.assert_called_once()

        app._cmd_down_time = None
        app_method("_start_dictation_capture_if_ready", scope)(app)
        self.assertEqual(timer.call_count, 1)

    def test_replacement_capture_starts_after_old_worker_exits(self):
        session = DictationSessionController()
        old = session.start_capture()
        session.begin_processing(old)
        session.invalidate()
        worker_active = Mock(side_effect=[True, False])
        timer = Mock()
        capture_thread = Mock()
        app = SimpleNamespace(
            _shutdown_requested=False, _processing=False, _cmd_down_time=1.0,
            _dictation_capture_thread_active=Mock(return_value=False),
            _dictation_capture_worker_active=worker_active,
            _finish_active_dictation_capture_worker_async=Mock(), _maybe_start=Mock(),
            _log=Mock(), _log_startup_event=Mock(), _record_thread=Mock(),
            _dictation_session=session, _dictation_hotkey_started_at=1.0,
            _dictation_capture_generation=2, _start_dictation_capture_startup_watchdog=Mock(),
        )
        scope = {
            "threading": SimpleNamespace(Timer=timer, Thread=Mock(return_value=capture_thread)),
            "time": time, "DICTATION_CAPTURE_WORKER_ABORT_TIMEOUT_SECONDS": 0.35,
            "SHIFT_KEY_CODES": (56, 60), "any_key_is_pressed": lambda _: False,
            "dictation_language_mode_for_shift": lambda shift: "en",
        }
        start = app_method("_start_dictation_capture_if_ready", scope)
        start(app)
        self.assertFalse(session.is_current(old))
        start(app)
        self.assertEqual(session.state, "recording")
        self.assertTrue(app._recording)
        self.assertEqual(app._dictation_capture_generation, 3)
        capture_thread.start.assert_called_once()

    def test_failed_settings_write_keeps_session_choices_and_reports_nonmodal_issue(self):
        save = Mock(side_effect=OSError("disk full"))
        app = SimpleNamespace(_settings={}, _dictation_input_index=None, _dictation_model_key="turbo",
                              _audio_mode="off", _dictation_debug_capture=False,
                              _dictation_processing_stats={}, _prompt_glossary_terms=(),
                              _processed_requests_total=2275,
                              _settings_lock=threading.RLock(),
                              _log=Mock(), _report_dictation_issue=Mock())
        scope = {"save_app_settings": save, "APP_SETTINGS_DIR": "/tmp/settings",
                 "DICTATION_DEBUG_SETTINGS_KEY": "debug", "DICTATION_DEBUG_USER_SET_SETTINGS_KEY": "debug_user",
                 "DICTATION_PROCESSED_REQUESTS_SETTINGS_KEY": "dictation_processed_requests",
                 "dictation_processing_stats_to_settings": lambda stats: {}}
        app_method("_save_settings", scope)(app)
        self.assertEqual(app._settings["dictation_model_key"], "turbo")
        self.assertEqual(app._settings["dictation_processed_requests"], 2275)
        self.assertEqual(app._report_dictation_issue.call_args.args[0], "Settings not saved")
        self.assertIn("disk full", app._report_dictation_issue.call_args.args[1])
        self.assertFalse(app._report_dictation_issue.call_args.kwargs["show_hud"])
        app._log.assert_called_once()
