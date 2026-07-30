import json
import tempfile
import unittest
from pathlib import Path

from dictation_restart import (
    RESTART_HUD_VISIBLE_SECONDS,
    RESTART_RELAUNCH_DELAY_SECONDS,
    RESTART_RELAUNCH_WAIT_TIMEOUT_SECONDS,
    app_bundle_path_for_executable,
    delayed_relaunch_helper_command,
    dictation_restart_helper_executable,
    relaunch_command_for_process,
    restart_marker_payload,
    restart_marker_remaining_seconds,
    restart_modifier_hotkey_pressed,
    write_restart_marker,
)
from keyboard_state import LEFT_OPTION_KEY_CODE, RIGHT_COMMAND_KEY_CODE


class DictationRestartTests(unittest.TestCase):
    def test_bundle_executable_relaunches_directly(self):
        executable = "/Applications/LWhis Dictation.app/Contents/MacOS/LWhis Dictation"

        self.assertEqual(
            relaunch_command_for_process(executable=executable, argv=["app_dictation.py"]),
            [executable],
        )

    def test_bundle_helper_relaunches_directly(self):
        executable = "/Applications/LWhis Dictation.app/Contents/Helpers/LWhis Dictation"

        self.assertEqual(
            relaunch_command_for_process(executable=executable, argv=["app_dictation.py"]),
            [executable],
        )

    def test_source_run_relaunches_current_python_script(self):
        self.assertEqual(
            relaunch_command_for_process(
                executable="/repo/venv/bin/python",
                argv=["/repo/app_dictation.py"],
            ),
            ["/repo/venv/bin/python", "/repo/app_dictation.py"],
        )

    def test_app_bundle_path_detects_macos_bundle_executable(self):
        self.assertEqual(
            app_bundle_path_for_executable(
                "/Users/example/lwhis/LWhis Dictation.app/Contents/MacOS/LWhis Dictation"
            ),
            Path("/Users/example/lwhis/LWhis Dictation.app"),
        )

    def test_dictation_restart_helper_is_detected_from_app_executable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            helpers = Path(tmpdir) / "LWhis Dictation.app" / "Contents" / "Helpers"
            helpers.mkdir(parents=True)
            app_executable = helpers / "LWhis Dictation"
            restart_helper = helpers / "LWhis Dictation Restart.app" / "Contents" / "MacOS" / "LWhis Dictation Restart"
            restart_helper.parent.mkdir(parents=True)
            app_executable.write_text("")
            restart_helper.write_text("")

            self.assertEqual(
                dictation_restart_helper_executable(executable=app_executable),
                str(restart_helper),
            )

    def test_delayed_relaunch_helper_waits_before_spawning_target(self):
        command = delayed_relaunch_helper_command(
            ["/Applications/LWhis Dictation.app/Contents/MacOS/LWhis Dictation"],
            helper_executable="/repo/venv/bin/python",
            delay_seconds=1.25,
            wait_pid=1234,
            wait_timeout_seconds=2.0,
            log_path="/tmp/lwhis.log",
        )

        self.assertEqual(command[0], "/repo/venv/bin/python")
        self.assertEqual(command[1], "-c")
        self.assertEqual(
            json.loads(command[3]),
            ["/Applications/LWhis Dictation.app/Contents/MacOS/LWhis Dictation"],
        )
        self.assertEqual(command[4], "1.25")
        self.assertEqual(command[5], "1234")
        self.assertEqual(command[6], "2")
        self.assertEqual(command[7], "/tmp/lwhis.log")
        self.assertIn("time.sleep", command[2])
        self.assertIn("restart helper", command[2])
        self.assertIn("os.kill(wait_pid, 0)", command[2])
        self.assertIn("subprocess.Popen", command[2])

    def test_default_restart_delay_allows_first_hud_phase_and_lock_release(self):
        self.assertGreaterEqual(RESTART_RELAUNCH_DELAY_SECONDS, 1.0)
        self.assertLess(RESTART_RELAUNCH_DELAY_SECONDS, RESTART_HUD_VISIBLE_SECONDS)
        self.assertGreater(RESTART_RELAUNCH_WAIT_TIMEOUT_SECONDS, 0.0)
        self.assertLessEqual(RESTART_RELAUNCH_WAIT_TIMEOUT_SECONDS, 2.0)

    def test_restart_marker_payload_expires_after_visible_window(self):
        self.assertEqual(
            restart_marker_payload(now=10.0, visible_seconds=3.0),
            {"expires_at": 13.0},
        )

    def test_restart_marker_reports_remaining_hud_time(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            marker = Path(tmpdir) / "restart_hud.json"

            self.assertTrue(write_restart_marker(marker, now=10.0, visible_seconds=3.0))

            self.assertAlmostEqual(
                restart_marker_remaining_seconds(marker, now=11.25),
                1.75,
            )
            self.assertFalse(marker.exists())

    def test_expired_restart_marker_is_removed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            marker = Path(tmpdir) / "restart_hud.json"
            write_restart_marker(marker, now=10.0, visible_seconds=3.0)

            self.assertEqual(restart_marker_remaining_seconds(marker, now=13.5), 0.0)
            self.assertFalse(marker.exists())

    def test_restart_hotkey_matches_right_command_with_option_modifier(self):
        command_mask = 1 << 20
        option_mask = 1 << 19
        flags = command_mask | option_mask

        self.assertTrue(
            restart_modifier_hotkey_pressed(
                RIGHT_COMMAND_KEY_CODE,
                flags,
                command_mask=command_mask,
                option_mask=option_mask,
            )
        )

    def test_restart_hotkey_ignores_option_without_right_command(self):
        command_mask = 1 << 20
        option_mask = 1 << 19
        flags = command_mask | option_mask

        self.assertFalse(
            restart_modifier_hotkey_pressed(
                LEFT_OPTION_KEY_CODE,
                flags,
                command_mask=command_mask,
                option_mask=option_mask,
                right_command_down=False,
            )
        )
        self.assertTrue(
            restart_modifier_hotkey_pressed(
                LEFT_OPTION_KEY_CODE,
                flags,
                command_mask=command_mask,
                option_mask=option_mask,
                right_command_down=True,
            )
        )


if __name__ == "__main__":
    unittest.main()
