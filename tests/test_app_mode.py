import unittest
from pathlib import Path


class AppModeTests(unittest.TestCase):
    def test_monolith_mode_uses_legacy_and_domain_locks(self):
        from app_mode import APP_MODE_MONOLITH, app_mode_config

        config = app_mode_config(APP_MODE_MONOLITH, app_dir=Path("/app"))

        self.assertTrue(config.enable_dictation)
        self.assertTrue(config.enable_live)
        self.assertEqual(config.app_name, "LWhis")
        self.assertEqual(
            [path.name for path in config.lock_files],
            [".lwhis.lock", ".lwhis-dictation.lock", ".lwhis-live.lock"],
        )

    def test_dictation_mode_uses_only_dictation_lock(self):
        from app_mode import APP_MODE_DICTATION, app_mode_config

        config = app_mode_config(APP_MODE_DICTATION, app_dir=Path("/app"))

        self.assertTrue(config.enable_dictation)
        self.assertFalse(config.enable_live)
        self.assertEqual(config.app_name, "LWhis Dictation")
        self.assertEqual([path.name for path in config.lock_files], [".lwhis-dictation.lock"])

    def test_live_mode_uses_only_live_lock(self):
        from app_mode import APP_MODE_LIVE, app_mode_config

        config = app_mode_config(APP_MODE_LIVE, app_dir=Path("/app"))

        self.assertFalse(config.enable_dictation)
        self.assertTrue(config.enable_live)
        self.assertEqual(config.app_name, "LWhis Live")
        self.assertEqual([path.name for path in config.lock_files], [".lwhis-live.lock"])

    def test_live_mode_uses_memo_menu_bar_title(self):
        from app_mode import APP_MODE_LIVE, status_title_for_app_mode

        self.assertEqual(status_title_for_app_mode(APP_MODE_LIVE, "idle"), "📝")
        self.assertEqual(status_title_for_app_mode(APP_MODE_LIVE, "recording"), "📝")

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
