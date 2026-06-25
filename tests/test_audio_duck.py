import subprocess
import unittest

from audio_duck import (
    AUDIO_MODE_DUCK,
    AUDIO_MODE_MUTE,
    AppleScriptVolumeTarget,
    AudioDucker,
    VolumeController,
    VolumeUnavailable,
)


class FakeRun:
    def __init__(self, responses):
        self.responses = list(responses)
        self.commands = []

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        if not self.responses:
            return subprocess.CompletedProcess(command, 0, stdout="")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return subprocess.CompletedProcess(command, 0, stdout=response)


class AudioDuckTests(unittest.TestCase):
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
        run = FakeRun(["missing value\n", "81\n", "", ""])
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
            ],
        )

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
