"""Native layout smoke tests; panels are never ordered onto the user's screen."""

import sys
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from dictation_feedback import DictationFeedback, HUD_STATE_ERROR, HUD_STATE_LISTENING, HUD_STATE_PROCESSING
from tests.test_dictation_session import app_method


@unittest.skipUnless(sys.platform == "darwin", "macOS AppKit layout")
class NativeDictationFeedbackTests(unittest.TestCase):
    def test_error_and_normal_states_use_actual_text_fields_without_overlapping(self):
        import AppKit

        AppKit.NSApplication.sharedApplication()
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
        try:
            with patch.object(AppKit, "NSPanel", OffscreenPanel):
                for state in (HUD_STATE_LISTENING, HUD_STATE_ERROR, HUD_STATE_PROCESSING, HUD_STATE_ERROR):
                    feedback._show_hud(state, error_title="Text could not be pasted",
                                       error_detail="Use Copy Last Dictation in the menu, then paste into your field.")
                    self.assertIsNotNone(feedback._label)
                    if state == HUD_STATE_ERROR:
                        self.assertEqual(feedback._label.stringValue(), "Text could not be pasted")
                        self.assertFalse(feedback._detail_label.isHidden())
                        self.assertTrue(feedback._timer_label.isHidden())
                        title, detail = feedback._label.frame(), feedback._detail_label.frame()
                        self.assertLessEqual(detail.origin.y + detail.size.height, title.origin.y)
                        measured = feedback._detail_label.cell().cellSizeForBounds_(feedback._detail_label.bounds())
                        self.assertLessEqual(measured.height, detail.size.height)
                    elif feedback._detail_label is not None:
                        self.assertTrue(feedback._detail_label.isHidden())
                        self.assertEqual(feedback._panel.frame().size.height, 30)
            feedback._log.assert_not_called()
            self.assertTrue(all(not panel.isVisible() for panel in panels))
        finally:
            for panel in panels:
                panel.close()

    def test_actual_rumps_submenu_shows_issue_on_creation_and_after_refresh(self):
        import AppKit
        import rumps

        AppKit.NSApplication.sharedApplication()
        app = SimpleNamespace(_last_issue=("12:34:56", "Paste failed", "Use Copy Last Dictation, then paste manually."),
                              _on_copy_issue_details=lambda _: None)
        for name in ("_make_submenu", "_make_issue_menu", "_refresh_issue_menu"):
            setattr(app, name, MethodType(app_method(name, {"rumps": rumps}), app))
        app._make_issue_menu()
        self.assertEqual(app._issue_menu.title, "Last Issue: Text could not be pasted")
        self.assertEqual(app._issue_menu._menu.numberOfItems(), 4)
        app._last_issue = None
        app._refresh_issue_menu()
        self.assertEqual(app._issue_menu._menu.numberOfItems(), 1)
        self.assertEqual(app._issue_menu._menu.itemAtIndex_(0).title(), "No issues this session")
