import ctypes
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from dictation_paste_hotkey import (
    COMMAND_FLAG, FLAGS_CHANGED, KEY_DOWN, KEY_UP, LEFT_COMMAND_FLAG,
    PASTE_LAST_EVENT_TAG, RIGHT_COMMAND_FLAG, RIGHT_COMMAND_KEY,
    TAP_DISABLED_EVENTS, V_KEY, PasteLastChord, PasteLastEventTap,
)
from dictation_session import DictationSessionController
from tests import test_dictation_cancel
from tests.test_dictation_session import app_method


RIGHT_COMMAND = COMMAND_FLAG | RIGHT_COMMAND_FLAG


class PasteLastChordTests(unittest.TestCase):
    def test_only_unmodified_right_command_v_triggers(self):
        for flags, expected in (
            (RIGHT_COMMAND, "trigger"), (RIGHT_COMMAND | (1 << 16), "trigger"),
            (COMMAND_FLAG | LEFT_COMMAND_FLAG, "pass"), (COMMAND_FLAG, "pass"),
            (0, "pass"), (RIGHT_COMMAND | LEFT_COMMAND_FLAG, "pass"),
            (RIGHT_COMMAND | (1 << 17), "pass"), (RIGHT_COMMAND | (1 << 18), "pass"),
            (RIGHT_COMMAND | (1 << 19), "pass"),
        ):
            with self.subTest(flags=flags):
                chord = PasteLastChord()
                self.assertEqual(chord.handle(KEY_DOWN, V_KEY, flags), expected)
                self.assertEqual(chord.command_consumed, expected == "trigger")

    def test_repeat_and_release_never_leak_an_ordinary_paste(self):
        chord = PasteLastChord()
        self.assertEqual(chord.handle(KEY_DOWN, V_KEY, RIGHT_COMMAND), "trigger")
        self.assertEqual(chord.handle(KEY_DOWN, V_KEY, RIGHT_COMMAND, repeat=True), "swallow")
        self.assertEqual(chord.handle(FLAGS_CHANGED, RIGHT_COMMAND_KEY, 0), "pass")
        self.assertFalse(chord.command_consumed)
        self.assertEqual(chord.handle(KEY_DOWN, V_KEY, 0, repeat=True), "swallow")
        self.assertEqual(chord.handle(KEY_UP, V_KEY, 0), "swallow")
        self.assertEqual(chord.handle(KEY_DOWN, V_KEY, 0), "pass")
        self.assertEqual(chord.handle(KEY_UP, V_KEY, 0), "pass")

    def test_repeated_v_press_can_paste_again_without_restarting_capture(self):
        chord = PasteLastChord()
        for _ in range(2):
            self.assertEqual(chord.handle(KEY_DOWN, V_KEY, RIGHT_COMMAND), "trigger")
            self.assertEqual(chord.handle(KEY_UP, V_KEY, RIGHT_COMMAND), "swallow")
            self.assertTrue(chord.command_consumed)
        chord.handle(FLAGS_CHANGED, RIGHT_COMMAND_KEY, 0)
        self.assertFalse(chord.command_consumed)

    def test_tagged_synthetic_paste_passes_even_while_physical_v_is_down(self):
        chord = PasteLastChord()
        chord.handle(KEY_DOWN, V_KEY, RIGHT_COMMAND)
        for event_type in (KEY_DOWN, KEY_UP):
            self.assertEqual(chord.handle(event_type, V_KEY, COMMAND_FLAG, tag=PASTE_LAST_EVENT_TAG), "pass")
        self.assertTrue(chord.command_consumed)
        self.assertEqual(chord.handle(KEY_UP, V_KEY, 0), "swallow")

    def test_other_keys_and_initial_repeat_pass(self):
        chord = PasteLastChord()
        self.assertEqual(chord.handle(KEY_DOWN, 0, RIGHT_COMMAND), "pass")
        self.assertEqual(chord.handle(KEY_DOWN, V_KEY, RIGHT_COMMAND, repeat=True), "pass")
        self.assertFalse(chord.command_consumed)

    def test_native_callback_consumes_trigger_even_if_dispatch_fails(self):
        trigger = Mock(side_effect=RuntimeError("dispatch failed"))
        log = Mock()
        tap = PasteLastEventTap(trigger, log=log)
        fields = {9: V_KEY, 8: 0, 42: 0}
        tap._cg = SimpleNamespace(
            CGEventGetIntegerValueField=lambda event, field: fields[field],
            CGEventGetFlags=lambda event: RIGHT_COMMAND,
        )
        self.assertIsNone(tap._handle_event(None, KEY_DOWN, 123, None))
        trigger.assert_called_once()
        log.assert_called_once()
        fields[42] = PASTE_LAST_EVENT_TAG
        self.assertEqual(tap._handle_event(None, KEY_DOWN, 123, None), 123)
        self.assertEqual(trigger.call_count, 1)

    def test_disabled_tap_reenables_without_dispatching_a_paste(self):
        trigger = Mock()
        tap = PasteLastEventTap(trigger)
        tap._tap = 100
        tap._cg = SimpleNamespace(CGEventTapEnable=Mock())
        for event_type in TAP_DISABLED_EVENTS:
            self.assertIsNone(tap._handle_event(None, event_type, None, None))
        self.assertEqual(tap._cg.CGEventTapEnable.call_count, 2)
        trigger.assert_not_called()


class PasteLastAppTests(unittest.TestCase):
    def make_app(self, *, state="idle", text="First sentence.\nSecond sentence."):
        app = SimpleNamespace(
            _dictation_session=DictationSessionController(), _dictation_feedback=Mock(), _log=Mock(),
            _last_dictation_text=text, _paste_last_in_flight=False, _cmd_down_time=1.0,
            _report_dictation_issue=Mock(), _cancel_pending_dictation_asr=Mock(),
        )
        test_dictation_cancel.DictationCancelTests().add_cancel_controls(app)
        if state == "hold":
            app._hold_timer = Mock()
        elif state != "idle":
            token = app._dictation_session.start_capture()
            if state == "processing":
                app._dictation_session.begin_processing(token)
        self.workers = []
        self.post, self.paste, self.cue = Mock(return_value=True), Mock(return_value=True), Mock()
        self.thread = Mock(side_effect=lambda **kw: SimpleNamespace(
            start=lambda: self.workers.append(kw["target"])))
        scope = {
            "threading": SimpleNamespace(Thread=self.thread), "paste_text": self.paste,
            "post_paste_shortcut": self.post, "PASTE_LAST_EVENT_TAG": PASTE_LAST_EVENT_TAG,
            "play_audio_cue_async": self.cue, "AUDIO_CUE_TEXT_PASTED": "pasted",
        }
        self.trigger = lambda: app_method("_on_paste_last_hotkey", scope)(app)
        return app

    def test_dispatch_is_async_and_copies_entire_last_dictation_before_cue(self):
        app = self.make_app()
        order = []
        def paste(text, **kwargs):
            self.assertEqual(text, "First sentence.\nSecond sentence.")
            self.assertFalse(kwargs["restore_clipboard_after_paste"])
            self.assertTrue(kwargs["can_paste"]())
            kwargs["post_paste_shortcut"]()
            order.append("paste")
            return True
        self.paste.side_effect = paste
        self.cue.side_effect = lambda _: order.append("cue")
        self.trigger()
        self.paste.assert_not_called()
        self.cue.assert_not_called()
        self.assertTrue(app._paste_last_in_flight)
        self.assertTrue(self.thread.call_args.kwargs["daemon"])
        self.workers[0]()
        self.post.assert_called_once_with(event_tag=PASTE_LAST_EVENT_TAG)
        self.assertEqual(order, ["paste", "cue"])
        self.assertFalse(app._paste_last_in_flight)
        app._report_dictation_issue.assert_not_called()

    def test_chord_cancels_pending_hold_capture_or_asr_before_dispatch(self):
        for state in ("hold", "recording", "processing"):
            with self.subTest(state=state):
                app = self.make_app(state=state)
                token, hold = app._dictation_session.current, app._hold_timer
                self.trigger()
                self.assertIsNone(app._cmd_down_time)
                self.assertFalse(app._dictation_session.is_current(token))
                self.assertFalse(app._recording)
                self.assertFalse(app._processing)
                if hold:
                    hold.cancel.assert_called_once()
                app._cancel_pending_dictation_asr.assert_called_once()
                app._finish_active_dictation_capture_worker_async.assert_called_once()
                app._restore_audio_duck_async.assert_called_once()
                self.assertEqual(len(self.workers), 1)

    def test_empty_last_dictation_does_not_paste_old_clipboard_or_show_blocking_hud(self):
        app = self.make_app(state="hold", text="")
        self.trigger()
        self.assertEqual(self.workers, [])
        self.paste.assert_not_called()
        self.assertIsNone(app._cmd_down_time)
        self.assertFalse(app._report_dictation_issue.call_args.kwargs["show_hud"])

    def test_duplicate_trigger_does_not_start_overlapping_pastes(self):
        app = self.make_app()
        self.trigger()
        self.trigger()
        self.assertEqual(len(self.workers), 1)
        self.workers.pop()()
        self.trigger()
        self.assertEqual(len(self.workers), 1)

    def test_shutdown_is_checked_before_dispatch_and_again_by_worker(self):
        app = self.make_app()
        app._shutdown_requested = True
        self.trigger()
        self.assertEqual(self.workers, [])
        app._shutdown_requested = False
        self.trigger()
        app._shutdown_requested = True
        self.paste.side_effect = lambda text, **kwargs: kwargs["can_paste"]()
        self.workers[0]()
        self.cue.assert_not_called()
        app._report_dictation_issue.assert_not_called()

    def test_failed_paste_releases_busy_flag_and_reports_nonmodal_issue(self):
        app = self.make_app()
        self.paste.return_value = False
        self.trigger()
        self.workers[0]()
        self.assertFalse(app._paste_last_in_flight)
        self.cue.assert_not_called()
        self.assertFalse(app._report_dictation_issue.call_args.kwargs["show_hud"])

    def test_capture_timer_cannot_restart_recording_while_chord_consumes_command(self):
        app = SimpleNamespace(
            _shutdown_requested=False, _processing=False, _cmd_down_time=1.0,
            _paste_last_hotkey=SimpleNamespace(command_consumed=True),
            _dictation_capture_thread_active=Mock(),
        )
        app_method("_start_dictation_capture_if_ready")(app)
        app._dictation_capture_thread_active.assert_not_called()


@unittest.skipUnless(sys.platform == "darwin" and os.environ.get("LWHIS_NATIVE_UI_TESTS") == "1",
                     "native keyboard events: use the accessory launcher with LWHIS_NATIVE_UI_TESTS=1")
class NativePasteLastTests(unittest.TestCase):
    def test_tap_setup_and_cleanup_with_a_pass_through_callback(self):
        from pasteboard import is_accessibility_trusted

        if not is_accessibility_trusted():
            self.skipTest("accessory test process needs Accessibility for an active event tap")
        tap = PasteLastEventTap(Mock())
        tap._handle_event = lambda proxy, event_type, event, refcon: event
        try:
            self.assertTrue(tap.start())
            self.assertTrue(tap.start())
            self.assertTrue(tap._source)
        finally:
            tap.close()
            tap.close()
        self.assertIsNone(tap._tap)
        self.assertIsNone(tap._source)

    def test_real_coregraphics_events_are_consumed_and_tagged_events_pass_without_posting(self):
        trigger = Mock()
        tap = PasteLastEventTap(trigger)
        # Configure the real APIs, but never attach a tap or post keyboard events.
        tap._cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        cg = tap._cg
        cg.CGEventCreateKeyboardEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_bool]
        cg.CGEventCreateKeyboardEvent.restype = ctypes.c_void_p
        cg.CGEventSetFlags.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        cg.CGEventGetFlags.argtypes = [ctypes.c_void_p]
        cg.CGEventGetFlags.restype = ctypes.c_uint64
        cg.CGEventSetIntegerValueField.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int64]
        cg.CGEventGetIntegerValueField.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        cg.CGEventGetIntegerValueField.restype = ctypes.c_int64
        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        event = cg.CGEventCreateKeyboardEvent(None, V_KEY, True)
        self.assertTrue(event)
        try:
            cg.CGEventSetFlags(event, COMMAND_FLAG | LEFT_COMMAND_FLAG)
            self.assertEqual(tap._handle_event(None, KEY_DOWN, event, None), event)
            trigger.assert_not_called()
            cg.CGEventSetFlags(event, RIGHT_COMMAND)
            self.assertIsNone(tap._handle_event(None, KEY_DOWN, event, None))
            trigger.assert_called_once()
            cg.CGEventSetIntegerValueField(event, 42, PASTE_LAST_EVENT_TAG)
            self.assertEqual(tap._handle_event(None, KEY_DOWN, event, None), event)
            self.assertEqual(trigger.call_count, 1)
        finally:
            cf.CFRelease(event)
