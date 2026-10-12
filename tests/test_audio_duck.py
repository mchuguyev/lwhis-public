import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from audio_duck import (
    AUDIO_MODE_DUCK,
    AUDIO_MODE_MUTE,
    APPLE_SCRIPT_TIMEOUT_SECONDS,
    AppleScriptVolumeTarget,
    AudioDucker,
    VolumeController,
    VolumeUnavailable,
)


class FakeRun:
    def __init__(self, responses):
        self.responses = list(responses)
        self.commands = []
        self.options = []

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        self.options.append(kwargs)
        if not self.responses:
            return subprocess.CompletedProcess(command, 0, stdout="")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return subprocess.CompletedProcess(command, 0, stdout=response)


class AudioDuckTests(unittest.TestCase):
    def test_applescript_timeout_is_bounded_and_reported(self):
        run = FakeRun([subprocess.TimeoutExpired("osascript", 2)])
        target = AppleScriptVolumeTarget(
            name="system", get_script="get volume", set_script="set {volume}", run=run,
        )
        with self.assertRaisesRegex(VolumeUnavailable, "timed out"):
            target.get_volume()
        self.assertEqual(run.options[0]["timeout"], APPLE_SCRIPT_TIMEOUT_SECONDS)

    def test_failed_restore_retains_original_for_retry_and_blocks_reduck(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "volume.json"
            run = FakeRun(["80", "", OSError("temporary failure"), "", "80"])
            ducker = AudioDucker(controller=VolumeController(run=run), state_path=state_path)
            self.assertTrue(ducker.begin(AUDIO_MODE_DUCK))
            self.assertFalse(ducker.restore())
            self.assertEqual(json.loads(state_path.read_text())["original_volume"], 80)
            self.assertFalse(ducker.begin(AUDIO_MODE_DUCK))
            self.assertEqual(len(run.commands), 3)
            self.assertTrue(ducker.restore())
            self.assertFalse(state_path.exists())
            self.assertEqual(run.commands[-2][-1], "set volume output volume 80")
            self.assertEqual(run.commands[-1][-1], "output volume of (get volume settings)")
            self.assertFalse(ducker.restore())

    def test_timed_out_duck_setter_keeps_recovery_state(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "volume.json"
            run = FakeRun(["80", subprocess.TimeoutExpired("osascript", 2), "", "80"])
            ducker = AudioDucker(controller=VolumeController(run=run), state_path=state_path)
            self.assertFalse(ducker.begin(AUDIO_MODE_DUCK))
            self.assertTrue(state_path.exists())
            self.assertTrue(ducker.restore())
            self.assertEqual(run.commands[-2][-1], "set volume output volume 80")
            self.assertEqual(run.commands[-1][-1], "output volume of (get volume settings)")
            self.assertFalse(state_path.exists())

    def test_failed_startup_restore_cannot_overwrite_saved_volume(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "volume.json"
            first = AudioDucker(controller=VolumeController(run=FakeRun(["80", ""])),
                                state_path=state_path)
            self.assertTrue(first.begin(AUDIO_MODE_DUCK))
            run = FakeRun([OSError("temporary failure"), "", "80"])
            next_app = AudioDucker(controller=VolumeController(run=run), state_path=state_path)
            self.assertFalse(next_app.restore_pending_state())
            self.assertFalse(next_app.begin(AUDIO_MODE_DUCK))
            self.assertEqual(json.loads(state_path.read_text())["original_volume"], 80)
            self.assertTrue(next_app.restore())
            self.assertEqual(run.commands[-2][-1], "set volume output volume 80")
            self.assertEqual(run.commands[-1][-1], "output volume of (get volume settings)")

    def test_music_automation_denial_is_volume_unavailable(self):
        denied = subprocess.CalledProcessError(
            1,
            ["osascript", "-e", 'tell application "Music" to get sound volume'],
            stderr="Not authorized to send Apple events to Music.",
        )
        target = AppleScriptVolumeTarget(
            name="Music",
            get_script='tell application "Music" to get sound volume',
            set_script='tell application "Music" to set sound volume to {volume}',
            run=FakeRun([denied]),
        )

        with self.assertRaises(VolumeUnavailable) as ctx:
            target.get_volume()

        self.assertIn("Music AppleScript failed", str(ctx.exception))
        self.assertIn("Not authorized", str(ctx.exception))

    def test_duck_continues_when_music_automation_is_denied(self):
        denied = subprocess.CalledProcessError(
            1,
            ["osascript", "-e", 'tell application "Music" to get sound volume'],
            stderr="Not authorized to send Apple events to Music.",
        )
        messages = []
        run = FakeRun(["missing value\n", denied])
        ducker = AudioDucker(controller=VolumeController(run=run), log=messages.append)

        self.assertFalse(ducker.begin(AUDIO_MODE_DUCK))
        self.assertFalse(ducker.restore())
        self.assertEqual(
            run.commands,
            [
                ["osascript", "-e", "output volume of (get volume settings)"],
                ["osascript", "-e", 'tell application "Music" to get sound volume'],
            ],
        )
        self.assertTrue(any("duck failed" in message for message in messages))

    def test_duck_falls_back_to_music_volume_by_default_when_system_volume_is_missing(self):
        run = FakeRun(["missing value\n", "81\n", "", "", "81\n"])
        ducker = AudioDucker(controller=VolumeController(run=run), log=lambda _: None)

        self.assertTrue(ducker.begin(AUDIO_MODE_DUCK))
        self.assertTrue(ducker.restore())

        self.assertEqual(
            run.commands,
            [
                ["osascript", "-e", "output volume of (get volume settings)"],
                ["osascript", "-e", 'tell application "Music" to get sound volume'],
                ["osascript", "-e", 'tell application "Music" to set sound volume to 40'],
                ["osascript", "-e", 'tell application "Music" to set sound volume to 81'],
                ["osascript", "-e", 'tell application "Music" to get sound volume'],
            ],
        )

    def test_restore_keeps_recovery_state_when_music_ignores_successful_set(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "volume.json"
            run = FakeRun(["missing value\n", "80\n", "", "", "40\n", "", "80\n"])
            ducker = AudioDucker(controller=VolumeController(run=run), state_path=state_path)

            self.assertTrue(ducker.begin(AUDIO_MODE_DUCK))
            self.assertFalse(ducker.restore())
            self.assertTrue(ducker.has_pending_restore)
            self.assertEqual(json.loads(state_path.read_text())["original_volume"], 80)
            self.assertTrue(ducker.restore())
            self.assertFalse(ducker.has_pending_restore)
            self.assertFalse(state_path.exists())

    def test_mute_falls_back_to_music_volume_by_default_when_system_volume_is_missing(self):
        run = FakeRun(["missing value\n", "81\n"])
        ducker = AudioDucker(controller=VolumeController(run=run))

        self.assertTrue(ducker.begin(AUDIO_MODE_MUTE))
        self.assertEqual(
            run.commands[-1],
            ["osascript", "-e", 'tell application "Music" to set sound volume to 0'],
        )


if __name__ == "__main__":
    unittest.main()
