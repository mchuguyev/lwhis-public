import unittest

from pasteboard import accessibility_permission_alert


class AccessibilityPermissionMessageTests(unittest.TestCase):
    def test_missing_permission_message_tells_user_to_restart_after_enabling(self):
        alert = accessibility_permission_alert(trusted=False, settings_opened=True)

        self.assertEqual(alert["title"], "Restart LWhis after enabling Accessibility")
        self.assertIn("System Settings opened", alert["message"])
        self.assertIn("quit and reopen LWhis", alert["message"])

    def test_enabled_permission_message_confirms_access(self):
        alert = accessibility_permission_alert(trusted=True, settings_opened=True)

        self.assertEqual(alert["title"], "Accessibility is enabled")
        self.assertIn("automatic paste", alert["message"])


if __name__ == "__main__":
    unittest.main()
