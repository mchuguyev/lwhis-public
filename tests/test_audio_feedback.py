import unittest

from audio_feedback import (
    AUDIO_CUE_DICTATION_END,
    AUDIO_CUE_DICTATION_START,
    AUDIO_CUE_LONG_PROCESS_DONE,
    sound_name_for_cue,
)


class AudioFeedbackTests(unittest.TestCase):
    def test_known_cues_have_sound_names(self):
        self.assertEqual(sound_name_for_cue(AUDIO_CUE_DICTATION_START), "Tink")
        self.assertEqual(sound_name_for_cue(AUDIO_CUE_DICTATION_END), "Pop")
        self.assertEqual(sound_name_for_cue(AUDIO_CUE_LONG_PROCESS_DONE), "Glass")

    def test_unknown_cue_uses_fallback(self):
        self.assertEqual(sound_name_for_cue("unknown"), "Tink")


if __name__ == "__main__":
    unittest.main()
