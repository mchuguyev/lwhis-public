import contextlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import audit_public_source


ROOT = Path(__file__).resolve().parents[1]


class SourceFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="lwhis setup ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "source archive"
        self.root.mkdir()

    def write(self, name, content, executable=False):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        if executable:
            path.chmod(0o755)
        return path

    def copy(self, name):
        target = self.root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)

    def run_script(self, name, *args, **env):
        environment = dict(os.environ, PYTHON_BIN=sys.executable)
        environment.pop("LWHIS_COMMON_ROOT", None)
        environment.update(env)
        return subprocess.run(
            [str(self.root / name), *args], cwd=self.root.parent,
            env=environment, stdin=subprocess.DEVNULL, capture_output=True,
            text=True, timeout=15,
        )


class PublicSourceAuditTests(SourceFixture):
    def test_archive_does_not_need_git_or_scan_parent_repository(self):
        (self.root.parent / ".git").mkdir()
        (self.root.parent / "private.txt").write_text("EP" + "AM")
        self.write("README.md", "Public source")
        with patch.object(audit_public_source.subprocess, "run", side_effect=AssertionError("Git is not available")):
            self.assertEqual(audit_public_source.audit(self.root), ([], "source archive", 1))

    def test_archive_skips_generated_environment_bundles_and_caches(self):
        for name in ("venv/lib/private.txt", ".venv/private.txt", "build/private.txt", "dist/private.txt", "LWhis Dictation.app/private.txt", "module/__pycache__/x.pyc", "module.egg-info/private.txt"):
            self.write(name, "EP" + "AM")
        self.write("source.py", "print('Hello')")
        self.assertEqual(audit_public_source.audit(self.root), ([], "source archive", 1))

    def test_archive_rejects_runtime_and_secret_files(self):
        names = ("settings.json", "settings.local.json", "clip.wav", "clip.mp3", "clip.m4a", "clip.flac", ".env", ".env.local", "private.pem", "private.key", "lwhis.log", "audio_duck_state.json")
        for name in names:
            self.write(name, "local")
        problems, _, _ = audit_public_source.audit(self.root)
        self.assertEqual(len(problems), len(names))
        self.assertTrue(all("runtime or secret" in issue for issue in problems))

    def test_private_text_is_reported_without_printing_its_contents(self):
        token = "hf_" + "secret" * 3
        self.write("notes.txt", "Public\n" + token + "\n" + chr(0x410))
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            self.assertEqual(audit_public_source.main(["--root", str(self.root)]), 1)
        self.assertIn("notes.txt:2: private path or token-like value", errors.getvalue())
        self.assertIn("notes.txt:3: Cyrillic text", errors.getvalue())
        self.assertNotIn(token, errors.getvalue())

    def test_symlink_files_and_directories_are_rejected_without_reading_target(self):
        outside = self.root.parent / "outside.txt"
        outside.write_text("EP" + "AM")
        (self.root / "file.txt").symlink_to(outside)
        (self.root / "directory").symlink_to(self.root.parent, target_is_directory=True)
        problems, _, _ = audit_public_source.audit(self.root)
        self.assertEqual(len(problems), 2)
        self.assertTrue(all("symlink" in issue for issue in problems))

    def test_binary_assets_are_allowed(self):
        (self.root / "asset.png").write_bytes(b"\x89PNG\x00\xff")
        self.assertEqual(audit_public_source.audit(self.root), ([], "source archive", 1))

    def test_git_scans_tracked_and_untracked_source_but_not_ignored_runtime(self):
        subprocess.run(["git", "init", "-q", str(self.root)], check=True, capture_output=True)
        self.write(".gitignore", "venv/\nsettings.json\n")
        self.write("source.py", "print('Hello')")
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True, capture_output=True)
        self.write("venv/local.txt", "EP" + "AM")
        self.write("settings.json", "local")
        self.write("new.txt", "EP" + "AM")
        problems, mode, count = audit_public_source.audit(self.root)
        self.assertEqual(mode, "Git checkout")
        self.assertEqual(count, 3)
        self.assertEqual(problems, ["new.txt:1: private path or token-like value"])

    def test_worktree_git_file_uses_git_and_rejects_tracked_build_output(self):
        self.write(".git", "gitdir: elsewhere")
        files = b"LWhis Dictation.app/main\0venv/local.txt\0settings.json\0"
        with patch.object(audit_public_source.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, files)) as run:
            problems, mode, _ = audit_public_source.audit(self.root)
        self.assertEqual(mode, "Git checkout")
        self.assertEqual(len(problems), 3)
        self.assertIn("--others", run.call_args.args[0])

    def test_broken_git_metadata_fails_closed(self):
        self.write(".git", "invalid")
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            self.assertEqual(audit_public_source.main(["--root", str(self.root)]), 1)
        self.assertIn("cannot enumerate", errors.getvalue())

    def test_archive_shell_entrypoint_works_outside_source_directory(self):
        for name in ("scripts/audit_public_repo.sh", "scripts/python312.sh", "tools/audit_public_source.py"):
            self.copy(name)
        result = self.run_script("scripts/audit_public_repo.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("source archive", result.stdout)


class InstallerTests(SourceFixture):
    def bootstrap_fixture(self):
        for name in ("scripts/bootstrap_macos.sh", "scripts/setup_local_app.sh"):
            self.copy(name)
        self.write("lwhis_common/asr_audio_filter.py", "")
        self.write("bin/uname", '#!/bin/bash\nif [[ "$1" == "-s" ]]; then echo Darwin; else echo arm64; fi\n', True)
        self.write("bin/xcode-select", "#!/bin/bash\nexit 0\n", True)
        self.write("bin/xcrun", "#!/bin/bash\nexit 0\n", True)
        self.write("bin/python", '#!/bin/bash\nprintf "%s\\n" "$*" >> "$SETUP_CALLS"\n', True)
        self.write("scripts/python312.sh", '#!/bin/bash\nprintf "%s\\n" "$FAKE_PYTHON"\n', True)
        return {
            "PATH": str(self.root / "bin") + os.pathsep + os.environ["PATH"],
            "FAKE_PYTHON": str(self.root / "bin/python"),
            "SETUP_CALLS": str(self.root / "calls.txt"),
        }

    def test_check_only_does_not_install_build_launch_or_check_running_apps(self):
        env = self.bootstrap_fixture()
        result = self.run_script("scripts/setup_local_app.sh", "--check", **env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Prerequisites: OK", result.stdout)
        self.assertEqual((self.root / "calls.txt").read_text(), "-\n")
        self.assertFalse((self.root / "venv").exists())
        self.assertFalse((self.root / "LWhis Dictation.app").exists())

    def test_missing_command_line_tools_stops_before_python(self):
        env = self.bootstrap_fixture()
        self.write("bin/xcode-select", "#!/bin/bash\nexit 1\n", True)
        result = self.run_script("scripts/setup_local_app.sh", "--check", **env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("xcode-select --install", result.stderr)
        self.assertFalse((self.root / "calls.txt").exists())

    def test_missing_clang_is_not_mistaken_for_complete_tools(self):
        env = self.bootstrap_fixture()
        self.write("bin/xcrun", "#!/bin/bash\nexit 1\n", True)
        result = self.run_script("scripts/setup_local_app.sh", "--check", **env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Command Line Tools", result.stderr)

    def test_unsupported_platform_stops_early(self):
        env = self.bootstrap_fixture()
        self.write("bin/uname", "#!/bin/bash\necho Linux\n", True)
        result = self.run_script("scripts/setup_local_app.sh", "--check", **env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("macOS only", result.stderr)

    def test_broken_existing_environment_is_not_overwritten(self):
        env = self.bootstrap_fixture()
        python = self.write("venv/bin/python", "#!/bin/bash\nexit 1\n", True)
        original = python.read_bytes()
        result = self.run_script("scripts/setup_local_app.sh", "--check", **env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("move venv aside", result.stderr)
        self.assertEqual(python.read_bytes(), original)

    def test_python_override_is_validated(self):
        self.copy("scripts/python312.sh")
        result = self.run_script("scripts/python312.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), sys.executable)
        result = self.run_script("scripts/python312.sh", PYTHON_BIN="/missing/python3.12")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("PYTHON_BIN", result.stderr)

    def test_wrong_python_override_does_not_silently_use_another_python(self):
        self.copy("scripts/python312.sh")
        python = self.write("wrong python", "#!/bin/bash\nexit 1\n", True)
        result = self.run_script("scripts/python312.sh", PYTHON_BIN=str(python))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("working Python 3.12", result.stderr)

    def test_existing_python_is_discovered_without_path_or_override(self):
        self.copy("scripts/python312.sh")
        python = self.write("venv/bin/python", "#!/bin/bash\nexit 0\n", True)
        result = self.run_script("scripts/python312.sh", PYTHON_BIN="", PATH="/usr/bin:/bin")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), str(python))

    def test_command_wrapper_runs_all_setup_stages_in_archive_with_spaces(self):
        for name in ("Install.command", "scripts/setup_local_app.sh", "scripts/audit_public_repo.sh", "scripts/python312.sh", "tools/audit_public_source.py"):
            self.copy(name)
        for stage in ("bootstrap_macos", "run_tests", "build_app"):
            self.write(f"scripts/{stage}.sh", f'#!/bin/bash\necho {stage} >> stages.txt\n', True)
        result = self.run_script("Install.command", "--no-launch")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / "stages.txt").read_text().splitlines(), ["bootstrap_macos", "run_tests", "build_app"])
        self.assertIn("Public repository audit: OK (source archive", result.stdout)
        self.assertIn("Skip app launch", result.stdout)
        self.assertFalse((self.root / ".git").exists())

    def test_command_wrapper_preserves_failure_and_stops_setup(self):
        for name in ("Install.command", "scripts/setup_local_app.sh"):
            self.copy(name)
        self.write("scripts/bootstrap_macos.sh", "#!/bin/bash\nexit 17\n", True)
        result = self.run_script("Install.command", "--no-launch")
        self.assertEqual(result.returncode, 17)
        self.assertIn("Setup stopped (exit 17)", result.stderr)
        self.assertNotIn("Run verification tests", result.stdout)

    def test_unknown_options_fail_before_setup(self):
        self.copy("scripts/setup_local_app.sh")
        result = self.run_script("scripts/setup_local_app.sh", "--unknown")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Unknown option", result.stderr)


if __name__ == "__main__":
    unittest.main()
