import tempfile
import json
import subprocess
import unittest
from pathlib import Path
from unittest import mock

import asr_server_process


class ASRServerProcessTests(unittest.TestCase):
    def test_server_root_prefers_env_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.dict("os.environ", {"LWHIS_ASR_SERVER_ROOT": str(root)}):
                self.assertEqual(asr_server_process.resolve_server_root(app_dir=Path("/live")), root.resolve())

    def test_server_root_prefers_sibling_lwhis_when_present(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("os.environ", {}, clear=True):
            live = Path(tmp) / "lwhis-live"
            dictation = Path(tmp) / "lwhis"
            live.mkdir()
            dictation.mkdir()
            (dictation / "asr_server.py").write_text("# marker\n")

            self.assertEqual(asr_server_process.resolve_server_root(app_dir=live), dictation)

    def test_server_root_falls_back_to_current_app_dir(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("os.environ", {}, clear=True):
            app_dir = Path(tmp) / "lwhis-live"
            app_dir.mkdir()

            self.assertEqual(asr_server_process.resolve_server_root(app_dir=app_dir), app_dir)

    def test_renamed_dictation_prefers_its_own_server_over_named_sibling(self):
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "lwhis-public"
            sibling = Path(tmp) / "lwhis"
            for root in (app_dir, sibling):
                root.mkdir()
                (root / "asr_server.py").write_text("# marker\n")
            with mock.patch.dict("os.environ", {}, clear=True):
                self.assertEqual(asr_server_process.resolve_server_root(app_dir=app_dir), app_dir)

    def test_custom_common_source_can_also_locate_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "custom-dictation"
            source.mkdir()
            (source / "asr_server.py").write_text("# marker\n")
            with mock.patch.dict("os.environ", {"LWHIS_COMMON_ROOT": str(source)}, clear=True):
                self.assertEqual(asr_server_process.resolve_server_root(app_dir=Path(tmp) / "live"), source.resolve())

    def test_bundled_asr_helper_is_detected_from_app_executable(self):
        with tempfile.TemporaryDirectory() as tmp:
            contents = Path(tmp) / "LWhis Dictation.app" / "Contents"
            helpers = contents / "Helpers"
            macos = contents / "MacOS"
            helpers.mkdir(parents=True)
            macos.mkdir()
            app_executable = macos / "LWhis Dictation"
            asr_helper = helpers / "LWhis ASR Server.app" / "Contents" / "MacOS" / "LWhis ASR Server"
            asr_helper.parent.mkdir(parents=True)
            app_executable.write_text("")
            asr_helper.write_text("")

            self.assertEqual(
                asr_server_process.asr_server_python_executable(executable=app_executable),
                str(asr_helper),
            )

    def test_bundled_asr_helper_app_is_detected_from_app_executable(self):
        with tempfile.TemporaryDirectory() as tmp:
            contents = Path(tmp) / "LWhis Dictation.app" / "Contents"
            helpers = contents / "Helpers"
            macos = contents / "MacOS"
            helpers.mkdir(parents=True)
            macos.mkdir()
            app_executable = macos / "LWhis Dictation"
            asr_helper_app = helpers / "LWhis ASR Server.app"
            asr_helper = asr_helper_app / "Contents" / "MacOS" / "LWhis ASR Server"
            asr_helper.parent.mkdir(parents=True)
            app_executable.write_text("")
            asr_helper.write_text("")

            self.assertEqual(
                asr_server_process.bundled_helper_app(
                    asr_server_process.ASR_SERVER_PROCESS_NAME,
                    executable=app_executable,
                ),
                str(asr_helper_app),
            )

    def test_asr_tracker_helper_is_detected_from_nested_asr_server_executable(self):
        with tempfile.TemporaryDirectory() as tmp:
            helpers = Path(tmp) / "LWhis Dictation.app" / "Contents" / "Helpers"
            asr_executable = helpers / "LWhis ASR Server.app" / "Contents" / "MacOS" / "LWhis ASR Server"
            tracker_executable = helpers / "LWhis ASR Tracker.app" / "Contents" / "MacOS" / "LWhis ASR Tracker"
            asr_executable.parent.mkdir(parents=True)
            tracker_executable.parent.mkdir(parents=True)
            asr_executable.write_text("")
            tracker_executable.write_text("")

            self.assertEqual(
                asr_server_process.asr_tracker_python_executable(executable=asr_executable),
                str(tracker_executable),
            )

    def test_configure_asr_tracker_executable_sets_multiprocessing_executable(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracker_executable = Path(tmp) / "LWhis ASR Tracker"
            tracker_executable.write_text("")

            with mock.patch.dict("os.environ", {"LWHIS_ASR_TRACKER_HELPER": str(tracker_executable)}), mock.patch(
                "multiprocessing.set_executable"
            ) as set_executable:
                configured = asr_server_process.configure_asr_tracker_executable()

        self.assertEqual(configured, str(tracker_executable))
        set_executable.assert_called_once_with(str(tracker_executable))

    def test_start_process_runs_from_resolved_server_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(asr_server_process, "resolve_server_root", return_value=root), mock.patch(
                "subprocess.Popen"
            ) as popen:
                asr_server_process.start_asr_server_process()

        args, kwargs = popen.call_args
        self.assertEqual(args[0][0], "LWhis ASR Server")
        self.assertEqual(args[0][1:], [str(root.resolve() / "asr_server.py")])
        self.assertEqual(kwargs["executable"], asr_server_process.sys.executable)
        self.assertEqual(kwargs["cwd"], str(root))
        self.assertEqual(kwargs["env"]["LWHIS_ASR_SERVER_CHILD"], "1")

    def test_start_process_uses_launch_services_for_bundled_asr_helper_app(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            helpers = Path(tmp) / "LWhis Dictation.app" / "Contents" / "Helpers"
            root.mkdir()
            helpers.mkdir(parents=True)
            app_executable = helpers / "LWhis Dictation"
            asr_helper_app = helpers / "LWhis ASR Server.app"
            asr_helper = asr_helper_app / "Contents" / "MacOS" / "LWhis ASR Server"
            asr_helper.parent.mkdir(parents=True)
            app_executable.write_text("")
            asr_helper.write_text("")

            with mock.patch.object(asr_server_process, "resolve_server_root", return_value=root), mock.patch.object(
                asr_server_process.sys, "executable", str(app_executable)
            ), mock.patch("subprocess.Popen") as popen:
                asr_server_process.start_asr_server_process()

        args, kwargs = popen.call_args
        self.assertEqual(
            args[0],
            [
                asr_server_process.OPEN_COMMAND,
                "-n",
                "-W",
                "-g",
                "-j",
                str(asr_helper_app),
                "--args",
                str(root.resolve() / "asr_server.py"),
            ],
        )
        self.assertNotIn("executable", kwargs)
        self.assertEqual(kwargs["cwd"], str(root))

    def test_native_live_helper_loads_server_from_another_source_root(self):
        root = Path(__file__).resolve().parents[1]
        helper = (root.parent / "lwhis-live" / "LWhis Live.app" / "Contents" / "Helpers"
                  / "LWhis ASR Server.app" / "Contents" / "MacOS" / "LWhis ASR Server")
        if not helper.is_file():
            self.skipTest("Locally built Live helper is not available")
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            (source / "server_probe.py").write_text("VALUE = 'server-owned'\n")
            (source / "asr_server.py").write_text(
                "import json, server_probe\nprint(json.dumps(server_probe.VALUE))\n"
            )
            spec = asr_server_process.asr_server_launch_spec(server_root=source)
            completed = subprocess.run([str(helper), *spec["args"][1:]],
                                       capture_output=True, text=True, timeout=10)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(json.loads(completed.stdout), "server-owned")


if __name__ == "__main__":
    unittest.main()
