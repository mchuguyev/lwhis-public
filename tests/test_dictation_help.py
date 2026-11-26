import unittest

from dictation_help import (
    DICTATION_SHORTCUTS_HELP_WIDTH,
    dictation_shortcuts_help,
    show_dictation_shortcuts_help,
)


class DictationHelpTests(unittest.TestCase):
    def test_shortcuts_help_lists_available_hotkeys(self):
        alert = dictation_shortcuts_help()

        self.assertEqual(alert["title"], "LWhis Shortcuts")
        self.assertGreaterEqual(alert["width"], DICTATION_SHORTCUTS_HELP_WIDTH)
        self.assertIn("Right ⌘", alert["message"])
        self.assertIn("⇧ + Right ⌘", alert["message"])
        self.assertIn("⌥ + Right ⌘", alert["message"])
        self.assertIn("\n\n", alert["message"])
        self.assertEqual(len(alert["message"].split("\n\n")), 5)
        self.assertIn("Right ⌘ + V", alert["message"])
        self.assertIn("keep it on the clipboard", alert["message"])
        self.assertIn("Escape", alert["message"])
        self.assertNotIn("while recording", alert["message"])
        self.assertNotIn("stop recording now", alert["message"])
        self.assertNotIn("active capture", alert["message"])
        self.assertEqual(alert["ok"], "OK")

    def test_shortcuts_help_fallback_receives_alert_payload(self):
        calls = []

        def fallback(title, message, *, ok):
            calls.append((title, message, ok))
            return 1

        result = show_dictation_shortcuts_help(fallback_alert=fallback, force_fallback=True)

        self.assertEqual(result, 1)
        self.assertEqual(calls[0][0], "LWhis Shortcuts")
        self.assertIn("Right ⌘", calls[0][1])
        self.assertEqual(calls[0][2], "OK")


if __name__ == "__main__":
    unittest.main()
