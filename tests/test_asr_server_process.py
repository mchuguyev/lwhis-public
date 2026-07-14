import tempfile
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
        with tempfile.TemporaryDirectory() as tmp:
            live = Path(tmp) / "lwhis-live"
            dictation = Path(tmp) / "lwhis"
            live.mkdir()
            dictation.mkdir()
            (dictation / "asr_server.py").write_text("# marker\n")

            self.assertEqual(asr_server_process.resolve_server_root(app_dir=live), dictation)

    def test_server_root_falls_back_to_current_app_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "lwhis-live"
            app_dir.mkdir()

            self.assertEqual(asr_server_process.resolve_server_root(app_dir=app_dir), app_dir)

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
        self.assertEqual(args[0][1:], ["-m", "asr_server"])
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
                "-m",
                "asr_server",
            ],
        )
        self.assertNotIn("executable", kwargs)
        self.assertEqual(kwargs["cwd"], str(root))


if __name__ == "__main__":
    unittest.main()
