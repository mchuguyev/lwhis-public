import unittest
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

from dictation_help import (
    DICTATION_SHORTCUTS_HELP_WIDTH,
    DICTATION_SHORTCUT_ROWS,
    dictation_shortcuts_help,
    show_dictation_shortcuts_help,
)


class DictationHelpTests(unittest.TestCase):
    def test_shortcuts_help_lists_available_hotkeys(self):
        alert = dictation_shortcuts_help()

        self.assertEqual(alert["title"], "Keyboard shortcuts")
        self.assertLessEqual(DICTATION_SHORTCUTS_HELP_WIDTH, 560)
        self.assertIn("Right ⌘", alert["message"])
        self.assertIn("⇧ Shift + Right ⌘", alert["message"])
        self.assertIn("⌥ Option + Right ⌘", alert["message"])
        self.assertIn("\n\n", alert["message"])
        self.assertEqual(len(alert["message"].split("\n\n")), 5)
        self.assertIn("Left ⌘ + ⇧ Shift + V", alert["message"])
        self.assertNotIn("Right ⌘ + V", alert["message"])
        self.assertIn("keeps it on the clipboard", alert["message"])
        self.assertIn("Esc", alert["message"])
        self.assertNotIn("while recording", alert["message"])
        self.assertNotIn("stop recording now", alert["message"])
        self.assertNotIn("active capture", alert["message"])
        self.assertEqual(alert["ok"], "Done")
        self.assertEqual(DICTATION_SHORTCUT_ROWS[2][2], ("Left ⌘", "⇧ Shift", "V"))

    def test_help_reuses_nonmodal_panel_and_returns_immediately(self):
        panel, build, application = Mock(), Mock(), Mock()
        build.return_value = panel
        with patch.dict(sys.modules, {"AppKit": SimpleNamespace(NSApplication=application)}), \
                patch("dictation_help._shortcuts_panel", None), \
                patch("dictation_help._build_shortcuts_panel", build):
            self.assertIs(show_dictation_shortcuts_help(), panel)
            self.assertIs(show_dictation_shortcuts_help(), panel)
        build.assert_called_once()
        self.assertEqual(panel.makeKeyAndOrderFront_.call_count, 2)
        application.sharedApplication.return_value.runModalForWindow_.assert_not_called()

    def test_shortcuts_help_fallback_receives_alert_payload(self):
        calls = []

        def fallback(title, message, *, ok):
            calls.append((title, message, ok))
            return 1

        result = show_dictation_shortcuts_help(fallback_alert=fallback, force_fallback=True)

        self.assertEqual(result, 1)
        self.assertEqual(calls[0][0], "Keyboard shortcuts")
        self.assertIn("Right ⌘", calls[0][1])
        self.assertEqual(calls[0][2], "Done")


if __name__ == "__main__":
    unittest.main()
