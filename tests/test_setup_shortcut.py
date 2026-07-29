import os
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SetupShortcutTests(unittest.TestCase):
    def test_desktop_shortcut_script_uses_symlink_without_overwrite(self):
        script = ROOT / "scripts" / "create_desktop_shortcut.sh"
        source = script.read_text()

        self.assertTrue(os.access(script, os.X_OK))
        self.assertIn('ln -s "$APP_PATH" "$DEST_PATH"', source)
        self.assertIn("Refusing to replace existing file or folder", source)
        self.assertIn("Build it first with scripts/build_app.sh", source)

    def test_agent_setup_docs_point_to_shortcut_script(self):
        docs = (ROOT / "docs" / "AGENT_SETUP.md").read_text()

        self.assertIn("scripts/create_desktop_shortcut.sh", docs)
        self.assertIn("Use this script instead of copying the bundle", docs)


if __name__ == "__main__":
    unittest.main()
