import unittest

from audio_feedback import (
    AUDIO_CUE_DICTATION_END,
    AUDIO_CUE_DICTATION_START,
    AUDIO_CUE_LONG_PROCESS_DONE,
    preload_audio_cues,
    sound_name_for_cue,
)


class AudioFeedbackTests(unittest.TestCase):
    def test_known_cues_have_sound_names(self):
        self.assertEqual(sound_name_for_cue(AUDIO_CUE_DICTATION_START), "Tink")
        self.assertEqual(sound_name_for_cue(AUDIO_CUE_DICTATION_END), "Pop")
        self.assertEqual(sound_name_for_cue(AUDIO_CUE_LONG_PROCESS_DONE), "Glass")

    def test_unknown_cue_uses_fallback(self):
        self.assertEqual(sound_name_for_cue("unknown"), "Tink")

    def test_preload_allows_empty_cue_list(self):
        self.assertTrue(preload_audio_cues(cues=()))


if __name__ == "__main__":
    unittest.main()
