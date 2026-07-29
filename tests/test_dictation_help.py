import unittest

from dictation_help import dictation_shortcuts_help


class DictationHelpTests(unittest.TestCase):
    def test_shortcuts_help_lists_available_hotkeys(self):
        alert = dictation_shortcuts_help()

        self.assertEqual(alert["title"], "LWhis Shortcuts")
        self.assertIn("Right Command", alert["message"])
        self.assertIn("Shift + Right Command", alert["message"])
        self.assertIn("Option + Right Command", alert["message"])
        self.assertEqual(alert["ok"], "OK")


if __name__ == "__main__":
    unittest.main()
