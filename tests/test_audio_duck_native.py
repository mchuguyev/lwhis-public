import os
import subprocess
import sys
import unittest

from audio_duck import APPLE_SCRIPT_TIMEOUT_SECONDS, VolumeController


@unittest.skipUnless(
    sys.platform == "darwin" and os.environ.get("LWHIS_NATIVE_AUDIO_TESTS") == "1",
    "Set LWHIS_NATIVE_AUDIO_TESTS=1 on macOS for read-only Music checks",
)
class NativeAudioDuckTests(unittest.TestCase):
    def test_music_observer_reads_volume_in_application_context(self):
        running = subprocess.run(
            ["osascript", "-e", 'application "Music" is running'],
            capture_output=True,
            check=True,
            text=True,
            timeout=APPLE_SCRIPT_TIMEOUT_SECONDS,
        )
        if running.stdout.strip() != "true":
            self.skipTest("Music must already be running; the test does not launch it")

        controller = VolumeController()
        self.assertTrue(controller.select_target("Music"))
        volume = controller.get_observation_reader()()
        self.assertIsInstance(volume, int)
        self.assertGreaterEqual(volume, 0)
        self.assertLessEqual(volume, 100)


if __name__ == "__main__":
    unittest.main()
