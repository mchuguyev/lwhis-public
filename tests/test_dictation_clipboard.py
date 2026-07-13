import unittest

from dictation_clipboard import copied_dictation_notification_message


class DictationClipboardTests(unittest.TestCase):
    def test_copied_dictation_message_includes_text_on_new_line(self):
        self.assertEqual(
            copied_dictation_notification_message("hello there"),
            "Copied text:\nhello there",
        )

    def test_copied_dictation_message_truncates_long_text(self):
        self.assertEqual(
            copied_dictation_notification_message("abcdef", max_chars=4),
            "Copied text:\nabcd...",
        )


if __name__ == "__main__":
    unittest.main()
