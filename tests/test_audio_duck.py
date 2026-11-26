import json
from pathlib import Path
from dataclasses import FrozenInstanceError
import subprocess
import tempfile
import unittest
from unittest.mock import Mock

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

    def test_volume_values_remain_in_log_after_success_removes_recovery_state(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "volume.json"
            messages = []
            run = FakeRun(["missing value", "81", "", "", "81"])
            ducker = AudioDucker(
                controller=VolumeController(run=run), state_path=state_path,
                log=messages.append,
            )

            self.assertTrue(ducker.begin(AUDIO_MODE_DUCK))
            self.assertTrue(ducker.restore())
            self.assertFalse(state_path.exists())
            self.assertFalse(ducker.has_pending_restore)
            self.assertEqual(messages, [
                "[audio] Duck 50% using Music original_volume=81 target_volume=40",
                "[audio] restore verified controller=Music original_volume=81 target_volume=40 observed_volume=81",
            ])
            self.assertEqual(len(run.commands), 5, "Logging must not add volume queries")

    def test_failed_verification_logs_values_and_preserves_them_on_retry(self):
        messages = []
        run = FakeRun(["missing value", "80", "", "", "40", "", "80"])
        ducker = AudioDucker(controller=VolumeController(run=run), log=messages.append)

        self.assertTrue(ducker.begin(AUDIO_MODE_DUCK))
        self.assertFalse(ducker.restore())
        self.assertIn("original_volume=80 target_volume=40 observed_volume=40", messages[-1])
        self.assertTrue(ducker.restore())
        self.assertIn("original_volume=80 target_volume=40 observed_volume=80", messages[-1])
        self.assertEqual(len(run.commands), 7)

    def test_restore_timeout_does_not_report_an_unread_volume_as_verified(self):
        messages = []
        run = FakeRun(["80", "", "", subprocess.TimeoutExpired("osascript", 2)])
        ducker = AudioDucker(controller=VolumeController(run=run), log=messages.append)

        self.assertTrue(ducker.begin(AUDIO_MODE_DUCK))
        self.assertFalse(ducker.restore())
        self.assertTrue(ducker.has_pending_restore)
        self.assertIn("original_volume=80 target_volume=40 observed_volume=None", messages[-1])
        self.assertNotIn("restore verified", messages[-1])
        self.assertEqual(len(run.commands), 4)

    def test_timed_out_duck_logs_saved_original_and_target(self):
        messages = []
        run = FakeRun(["80", subprocess.TimeoutExpired("osascript", 2)])
        ducker = AudioDucker(controller=VolumeController(run=run), log=messages.append)

        self.assertFalse(ducker.begin(AUDIO_MODE_DUCK))
        self.assertTrue(ducker.has_pending_restore)
        self.assertIn("original_volume=80 target_volume=40", messages[-1])
        self.assertEqual(len(run.commands), 2)

    def test_observation_retains_values_and_reader_without_more_restore_io(self):
        observations = []
        run = FakeRun(["80", "", "", "80", "40"])
        controller = VolumeController(run=run)
        ducker = AudioDucker(controller=controller, on_restore_verified=observations.append)

        self.assertTrue(ducker.begin(AUDIO_MODE_DUCK))
        self.assertTrue(ducker.restore())
        self.assertFalse(ducker.has_pending_restore)
        self.assertEqual(len(run.commands), 4)
        observation, = observations
        self.assertEqual((observation.original_volume, observation.target_volume), (80, 40))
        self.assertGreater(observation.verified_at, 0)
        with self.assertRaises(FrozenInstanceError):
            observation.original_volume = 40
        controller.select_target("Music")
        self.assertEqual(observation.read_volume(), 40)
        self.assertEqual(run.commands[-1][-1], "output volume of (get volume settings)")
        self.assertFalse(ducker.has_pending_restore)

    def test_music_observation_guards_against_launching_a_closed_app(self):
        run = FakeRun(["missing value"])
        controller = VolumeController(run=run)
        controller.select_target("Music")
        with self.assertRaises(VolumeUnavailable):
            controller.get_observation_reader()()
        script = run.commands[0][-1]
        self.assertEqual(script, (
            'if application "Music" is running then\n'
            'tell application "Music"\n'
            'return sound volume\n'
            'end tell\n'
            'end if\nreturn missing value'
        ))
        self.assertNotIn("set sound volume", script)
        self.assertEqual(run.options[0]["timeout"], APPLE_SCRIPT_TIMEOUT_SECONDS)

    def test_failed_restore_only_schedules_observation_after_successful_retry(self):
        observations = []
        run = FakeRun(["80", "", "", "40", "", "80"])
        ducker = AudioDucker(controller=VolumeController(run=run), on_restore_verified=observations.append)
        self.assertTrue(ducker.begin(AUDIO_MODE_DUCK))
        self.assertFalse(ducker.restore())
        self.assertEqual(observations, [])
        self.assertTrue(ducker.restore())
        self.assertEqual(len(observations), 1)
        self.assertEqual(observations[0].original_volume, 80)
        self.assertFalse(ducker.restore())
        self.assertEqual(len(observations), 1)

    def test_observation_scheduling_failure_does_not_fail_successful_restore(self):
        messages = []
        observer = Mock(side_effect=RuntimeError("cannot start observer"))
        run = FakeRun(["80", "", "", "80"])
        ducker = AudioDucker(controller=VolumeController(run=run), log=messages.append,
                            on_restore_verified=observer)
        self.assertTrue(ducker.begin(AUDIO_MODE_DUCK))
        self.assertTrue(ducker.restore())
        self.assertFalse(ducker.has_pending_restore)
        self.assertIn("observation scheduling failed", messages[-1])
        self.assertEqual(len(run.commands), 4)

    def test_startup_recovery_also_preserves_observation_values(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "volume.json"
            old = AudioDucker(controller=VolumeController(run=FakeRun(["80", ""])),
                              state_path=state_path)
            self.assertTrue(old.begin(AUDIO_MODE_MUTE))
            observations = []
            run = FakeRun(["", "80"])
            new = AudioDucker(controller=VolumeController(run=run), state_path=state_path,
                              on_restore_verified=observations.append)
            self.assertTrue(new.restore_pending_state())
            self.assertEqual((observations[0].original_volume, observations[0].target_volume), (80, 0))
            self.assertFalse(state_path.exists())


if __name__ == "__main__":
    unittest.main()
