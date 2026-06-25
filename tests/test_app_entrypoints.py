import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class AppEntrypointTests(unittest.TestCase):
    def test_split_entrypoints_call_run_app_with_expected_modes(self):
        expectations = {
            "app_dictation.py": "APP_MODE_DICTATION",
        }

        for filename, mode_name in expectations.items():
            tree = ast.parse((ROOT / filename).read_text())
            names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
            self.assertIn("run_app", names)
            self.assertIn(mode_name, names)

    def test_dictation_app_exposes_run_app(self):
        tree = ast.parse((ROOT / "dictation_app.py").read_text())
        functions = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}

        self.assertIn("run_app", functions)

    def test_launcher_supports_configurable_entrypoint(self):
        launcher = (ROOT / "tools" / "lwhis_launcher.c").read_text()
        build_script = (ROOT / "tools" / "build_macos_app.sh").read_text()

        self.assertIn("LWHIS_ENTRYPOINT", launcher)
        self.assertIn("app_dictation.py", build_script)

    def test_run_script_defaults_to_dictation_entrypoint(self):
        run_script = (ROOT / "run.sh").read_text()

        self.assertIn('"$DIR/app_dictation.py"', run_script)
        self.assertNotIn('"$DIR/app.py"', run_script)
        self.assertNotIn('"$DIR/app_live.py"', run_script)

    def test_build_script_exposes_dictation_surface_only(self):
        build_script = (ROOT / "tools" / "build_macos_app.sh").read_text()

        self.assertIn("LWhis Dictation.app|LWhis Dictation|com.mikhail.lwhis.dictation|app_dictation.py|base", build_script)
        self.assertNotIn("LWhis.app|LWhis|com.mikhail.lwhis|app.py|base", build_script)
        self.assertNotIn("LWhis Live.app|LWhis Live|com.mikhail.lwhis.live|app_live.py|live", build_script)
        self.assertIn("tools/app_icons.py", build_script)


if __name__ == "__main__":
    unittest.main()
