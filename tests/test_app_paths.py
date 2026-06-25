import unittest
from pathlib import Path


class AppPathsTests(unittest.TestCase):
    def test_dictation_paths_use_library_not_documents(self):
        from app_paths import (
            dictation_cache_dir,
            dictation_debug_dir,
            dictation_logs_dir,
            dictation_runtime_dir,
            dictation_settings_dir,
        )

        home = Path("/Users/example")

        paths = [
            dictation_settings_dir(home=home),
            dictation_logs_dir(home=home),
            dictation_runtime_dir(home=home),
            dictation_cache_dir(home=home),
            dictation_debug_dir(home=home),
        ]

        for path in paths:
            self.assertIn("/Users/example/Library/", str(path))
            self.assertNotIn("/Users/example/Documents", str(path))

    def test_debug_dir_lives_in_caches(self):
        from app_paths import dictation_debug_dir

        self.assertEqual(
            dictation_debug_dir(home=Path("/Users/example")),
            Path("/Users/example/Library/Caches/LWhis Dictation/Debug Dictations"),
        )


if __name__ == "__main__":
    unittest.main()
