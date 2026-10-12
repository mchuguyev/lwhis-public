import unittest
from pathlib import Path


class AppModeTests(unittest.TestCase):
    def test_dictation_mode_uses_only_dictation_lock(self):
        from app_mode import APP_MODE_DICTATION, app_mode_config

        config = app_mode_config(APP_MODE_DICTATION, app_dir=Path("/app"))

        self.assertEqual(config.app_name, "LWhis Dictation")
        self.assertEqual([path.name for path in config.lock_files], [".lwhis-dictation.lock"])

    def test_other_modes_are_not_supported(self):
        from app_mode import app_mode_config, status_title_for_app_mode

        with self.assertRaises(ValueError):
            app_mode_config("other", app_dir=Path("/app"))
        with self.assertRaises(ValueError):
            status_title_for_app_mode("other", "idle")

    def test_dictation_processing_uses_writing_hand_menu_bar_title(self):
        from app_mode import APP_MODE_DICTATION, status_title_for_app_mode

        self.assertEqual(status_title_for_app_mode(APP_MODE_DICTATION, "idle"), "🎙")
        self.assertEqual(status_title_for_app_mode(APP_MODE_DICTATION, "recording"), "🎙")
        self.assertEqual(status_title_for_app_mode(APP_MODE_DICTATION, "processing"), "✍️")

    def test_dictation_restarting_uses_activity_menu_bar_title(self):
        from app_mode import APP_MODE_DICTATION, status_title_for_app_mode

        self.assertEqual(status_title_for_app_mode(APP_MODE_DICTATION, "restarting"), "🔄")

    def test_dictation_loading_uses_startup_menu_bar_title(self):
        from app_mode import APP_MODE_DICTATION, status_title_for_app_mode

        self.assertEqual(status_title_for_app_mode(APP_MODE_DICTATION, "loading"), "◌")


if __name__ == "__main__":
    unittest.main()
