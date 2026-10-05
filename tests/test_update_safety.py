from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import check_update_idle


ROOT = Path(__file__).resolve().parents[1]


class UpdateSafetyTests(unittest.TestCase):
    def test_native_apps_server_tracker_and_source_entrypoints_block_update(self):
        commands = [
            "/repo/LWhis Dictation.app/Contents/MacOS/LWhis Dictation",
            "/other/LWhis Live.app/Contents/MacOS/LWhis Live",
            "/repo/LWhis ASR Server.app/Contents/MacOS/LWhis ASR Server /repo/asr_server.py",
            "/repo/LWhis ASR Tracker.app/Contents/MacOS/LWhis ASR Tracker -s -c tracker",
            "/repo/venv/bin/python /repo/app_dictation.py",
            "/repo/venv/bin/python /repo/asr_server.py",
            "/repo/venv/bin/python /repo/dictation_capture_worker.py capture",
        ]
        for command in commands:
            self.assertEqual(check_update_idle.running_lwhis_processes(f"123 {command}"), [(123, command)])
        self.assertEqual(check_update_idle.running_lwhis_processes(
            "5 /repo/venv/bin/python tools/check_update_idle.py\n6 /repo/venv/bin/python -m unittest discover"), [])

    def test_process_check_fails_closed_and_does_not_stop_anything(self):
        for response in (subprocess.TimeoutExpired("ps", 5), OSError("not permitted")):
            with patch.object(check_update_idle.subprocess, "run", side_effect=response):
                self.assertEqual(check_update_idle.main(), 1)
        with patch.object(check_update_idle.subprocess, "run", return_value=SimpleNamespace(stdout="")) as run:
            self.assertEqual(check_update_idle.main(), 0)
            self.assertEqual(run.call_args.args[0], ["ps", "-axo", "pid=,command="])

    def test_bootstrap_and_build_guard_before_mutation_and_activate_only_after_smoke(self):
        build = (ROOT / "tools/build_macos_app.sh").read_text()
        bootstrap = (ROOT / "scripts/bootstrap_macos.sh").read_text()
        self.assertLess(bootstrap.index("tools/check_update_idle.py"), bootstrap.index("-m pip install"))
        self.assertLess(build.index("tools/check_update_idle.py"), build.index("mkdir -p"))
        self.assertIn('local app="$ROOT/.${display_name}.build.$$.app"', build)
        self.assertNotIn('rm -rf "$destination"', build)
        self.assertLess(build.index("LWHIS_LAUNCHER_SMOKE=1"), build.index('mv "$app" "$destination"'))
