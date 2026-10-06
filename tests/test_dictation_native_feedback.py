"""Native layout smoke tests; panels are never ordered onto the user's screen."""

import os
import sys
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from dictation_feedback import (
    DictationFeedback, HUD_STATE_ERROR, HUD_STATE_LISTENING, HUD_STATE_NO_SPEECH,
    HUD_STATE_PROCESSING, HUD_STATE_SECOND_ATTEMPT, HUD_STATE_UNRECOGNIZED,
    hud_label_for_state,
)
from dictation_issues import issue_hud_message
from tests.test_dictation_session import app_method


@unittest.skipUnless(sys.platform == "darwin" and os.environ.get("LWHIS_NATIVE_UI_TESTS") == "1",
                     "native layout: run scripts/test_native_ui.sh in a desktop session")
class NativeDictationFeedbackTests(unittest.TestCase):
    def test_error_and_normal_states_use_actual_text_fields_without_overlapping(self):
        import AppKit

        AppKit.NSApplication.sharedApplication().setActivationPolicy_(
            AppKit.NSApplicationActivationPolicyProhibited)
        panel_class = AppKit.NSPanel
        panels = []

        class OffscreenPanel:
            @classmethod
            def alloc(cls):
                return cls()

            def initWithContentRect_styleMask_backing_defer_(self, *args):
                self.panel = panel_class.alloc().initWithContentRect_styleMask_backing_defer_(*args)
                panels.append(self.panel)
                return self

            def orderFrontRegardless(self):
                pass

            def __getattr__(self, name):
                return getattr(self.panel, name)

        feedback = DictationFeedback(log=Mock())
        feedback._start_pulse = Mock()
        no_speech_detail = issue_hud_message("No speech detected", "")[1]
        try:
            with patch.object(AppKit, "NSPanel", OffscreenPanel):
                cases = (
                    (HUD_STATE_LISTENING, "", 800),
                    (HUD_STATE_ERROR, "Nothing was pasted. Please repeat the phrase.", 800),
                    (HUD_STATE_ERROR, "Use Copy Last Dictation in the menu, then paste into your field.", 800),
                    (HUD_STATE_ERROR, "Check the selected microphone and repeat the phrase. " * 8, 800),
                    (HUD_STATE_ERROR, "Check the selected microphone and repeat the phrase. " * 8, 320),
                    (HUD_STATE_ERROR, "Nothing was pasted. Please repeat the phrase.\n\n", 800),
                    (HUD_STATE_ERROR, no_speech_detail, 800),
                    (HUD_STATE_ERROR, no_speech_detail, 320),
                    (HUD_STATE_PROCESSING, "", 800),
                    (HUD_STATE_SECOND_ATTEMPT, "", 320),
                    (HUD_STATE_NO_SPEECH, "", 800),
                    (HUD_STATE_UNRECOGNIZED, "", 320),
                    (HUD_STATE_ERROR, "Nothing was pasted. Please repeat the phrase.", 800),
                )
                for state, message, screen_width in cases:
                    feedback._start_pulse.reset_mock()
                    error_title = "No speech detected" if message == no_speech_detail else "Text could not be pasted"
                    with patch("dictation_feedback._screen_rect_for_point", return_value=(0, 0, screen_width, 600)):
                        feedback._show_hud(
                            state,
                            error_title=error_title,
                            error_detail=message,
                            animated=state != HUD_STATE_SECOND_ATTEMPT,
                        )
                    self.assertIsNotNone(feedback._label)
                    if state == HUD_STATE_ERROR:
                        self.assertEqual(feedback._label.stringValue(), error_title)
                        self.assertFalse(feedback._detail_label.isHidden())
                        self.assertTrue(feedback._timer_label.isHidden())
                        title, detail = feedback._label.frame(), feedback._detail_label.frame()
                        self.assertLessEqual(detail.origin.y + detail.size.height, title.origin.y)
                        measured = feedback._detail_label.cell().cellSizeForBounds_(feedback._detail_label.bounds())
                        self.assertLessEqual(measured.height, detail.size.height)
                        self.assertLess(detail.size.height - measured.height, 1)
                        self.assertLessEqual(detail.size.height, 45)
                        self.assertEqual(feedback._panel.frame().size.height, 40 + detail.size.height)
                        self.assertFalse(feedback._detail_label.stringValue().endswith("\n"))
                        if message.startswith("Nothing was pasted"):
                            self.assertEqual(feedback._panel.frame().size.height, 55)
                        if error_title == "No speech detected":
                            self.assertNotIn("\n", feedback._detail_label.stringValue())
                            self.assertEqual(feedback._panel.frame().size.height, 55)
                    else:
                        self.assertEqual(feedback._panel.frame().size.height, 30)
                        if feedback._detail_label is not None:
                            self.assertTrue(feedback._detail_label.isHidden())
                        if state in (HUD_STATE_NO_SPEECH, HUD_STATE_UNRECOGNIZED,
                                     HUD_STATE_SECOND_ATTEMPT):
                            self.assertEqual(feedback._label.stringValue(), hud_label_for_state(state))
                            measured_width = AppKit.NSString.stringWithString_(
                                feedback._label.stringValue(),
                            ).sizeWithAttributes_({AppKit.NSFontAttributeName: feedback._label.font()}).width
                            self.assertLessEqual(measured_width, feedback._label.frame().size.width)
                            self.assertLessEqual(
                                feedback._label.frame().origin.x + feedback._label.frame().size.width,
                                feedback._panel.frame().size.width,
                            )
                            self.assertTrue(feedback._background_fill.isHidden())
                            if state == HUD_STATE_SECOND_ATTEMPT:
                                feedback._start_pulse.assert_not_called()
                feedback._start_pulse.reset_mock()
                with patch("dictation_feedback._screen_rect_for_point", return_value=(0, 0, 800, 600)):
                    with patch.object(feedback, "_schedule_auto_hide") as schedule_auto_hide:
                        feedback._show_hud(
                            HUD_STATE_PROCESSING, animated=False, auto_hide_seconds=0.5,
                        )
                schedule_auto_hide.assert_called_once_with(0.5)
                self.assertTrue(feedback._background_fill.isHidden())
                feedback._start_pulse.assert_not_called()
            feedback._log.assert_not_called()
            self.assertTrue(all(not panel.isVisible() for panel in panels))
        finally:
            for panel in panels:
                panel.close()

    def test_actual_rumps_submenu_shows_issue_on_creation_and_after_refresh(self):
        import AppKit
        import rumps

        AppKit.NSApplication.sharedApplication().setActivationPolicy_(
            AppKit.NSApplicationActivationPolicyProhibited)
        app = SimpleNamespace(
            _last_issue=("12:34:56", "Paste failed", "Use Copy Last Dictation, then paste manually."),
            _on_copy_issue_details=lambda _: None,
        )
        for name in ("_make_submenu", "_make_issue_menu", "_refresh_issue_menu"):
            setattr(app, name, MethodType(app_method(name, {"rumps": rumps}), app))
        issue_menu = app._make_issue_menu()
        self.assertIs(issue_menu, app._issue_menu)
        self.assertEqual(app._issue_menu.title, "Last Issue: Text could not be pasted")
        self.assertTrue(app._issue_menu._menuitem.isEnabled())
        self.assertEqual(app._issue_menu._menu.numberOfItems(), 4)
        app._last_issue = None
        app._refresh_issue_menu()
        self.assertEqual(app._issue_menu.title, "Last Issue")
        self.assertFalse(app._issue_menu._menuitem.isEnabled())
        self.assertEqual(app._issue_menu._menu.numberOfItems(), 0)
