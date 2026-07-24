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

    def test_bundle_launcher_uses_native_executables_for_process_names(self):
        launcher = (ROOT / "tools" / "lwhis_launcher.c").read_text()
        build_script = (ROOT / "tools" / "build_macos_app.sh").read_text()

        self.assertIn("LWHIS_ENTRYPOINT", launcher)
        self.assertIn("resolve_project_root", launcher)
        self.assertIn("prepend_homebrew_path", launcher)
        self.assertIn('"/opt/homebrew/bin:/usr/local/bin"', launcher)
        self.assertIn('setenv("PATH"', launcher)
        self.assertIn('strstr(real_executable, ".app/Contents/")', launcher)
        self.assertIn('local out="$app/Contents/MacOS/$display_name"', build_script)
        self.assertIn('local helper="$app/Contents/Helpers/$display_name"', build_script)
        self.assertIn('compile_launcher "$out" "$entrypoint"', build_script)
        self.assertIn('cp "$ROOT/venv/pyvenv.cfg" "$app/Contents/pyvenv.cfg"', build_script)
        self.assertIn('ln -sfn "$ROOT/venv/lib" "$app/Contents/lib"', build_script)
        self.assertIn(
            'install_native_helper_app "$app" "$plist" "LWhis ASR Server" "$bundle_id.asr-server" "asr_server.py"',
            build_script,
        )
        self.assertIn(
            'install_native_helper_app "$app" "$plist" "LWhis ASR Tracker" "$bundle_id.asr-tracker" "asr_server.py"',
            build_script,
        )
        self.assertIn(
            'install_native_helper_app "$app" "$plist" "LWhis Dictation Restart" "$bundle_id.restart" "dictation_restart.py"',
            build_script,
        )
        self.assertIn('local python_helper="$helper_app/Contents/Helpers/$helper_name"', build_script)
        self.assertIn('cp "$ROOT/venv/pyvenv.cfg" "$helper_app/Contents/pyvenv.cfg"', build_script)
        self.assertIn('ln -sfn "$ROOT/venv/lib" "$helper_app/Contents/lib"', build_script)
        self.assertNotIn("exec -a", build_script)
        self.assertIn("app_dictation.py", build_script)

    def test_run_script_launches_app_bundle_through_launch_services(self):
        run_script = (ROOT / "run.sh").read_text()

        self.assertIn('"$DIR/scripts/build_app.sh"', run_script)
        self.assertIn('exec /usr/bin/open -W -g -j "$APP"', run_script)
        self.assertNotIn('venv/bin/python', run_script)
        self.assertNotIn('app_dictation.py', run_script)

    def test_build_script_exposes_dictation_surface_only(self):
        build_script = (ROOT / "tools" / "build_macos_app.sh").read_text()

        self.assertIn("LWhis Dictation.app|LWhis Dictation|com.mikhail.lwhis.dictation|app_dictation.py|base", build_script)
        self.assertNotIn("LWhis.app|LWhis|com.mikhail.lwhis|app.py|base", build_script)
        self.assertNotIn("LWhis Live.app|LWhis Live|com.mikhail.lwhis.live|app_live.py|live", build_script)
        self.assertIn("tools/app_icons.py", build_script)
        self.assertIn("lsregister", build_script)


if __name__ == "__main__":
    unittest.main()
