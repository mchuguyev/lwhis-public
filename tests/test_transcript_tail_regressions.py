import unittest

import numpy as np

from asr_audio_filter import should_keep_result, trim_repeated_transcript_tail


class TranscriptTailRegressionTests(unittest.TestCase):
    def test_non_tail_repetitions_do_not_remove_following_speech(self):
        for ending in ("Yes.", "The shipment must arrive tomorrow before noon at the main office."):
            text = "Please confirm. Please confirm. Please confirm. " + ending
            trim = trim_repeated_transcript_tail(text)
            self.assertFalse(trim.trimmed)
            self.assertEqual(trim.text, text)

    def test_ineligible_sentences_break_repetition_runs(self):
        text = "Please confirm. Yes. Please confirm. No. Please confirm."
        self.assertEqual(trim_repeated_transcript_tail(text).text, text)

    def test_real_repeated_tail_is_still_trimmed(self):
        text = "The shipment must arrive tomorrow before noon at the main office."
        trim = trim_repeated_transcript_tail(text + " Please confirm." * 3)
        self.assertTrue(trim.trimmed)
        self.assertEqual(trim.text, text)

    def test_both_product_profiles_keep_supported_text_after_repetitions(self):
        text = "Please confirm." * 3 + " The shipment must arrive tomorrow before noon at the main office."
        t = np.arange(16000 * 5) / 16000
        audio = (0.04 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        result = {"text": text, "language": "en", "segments": [
            {"text": text, "start": 0.0, "end": 5.0, "no_speech_prob": 0.01},
        ]}
        for profile in ("dictation", "live"):
            self.assertTrue(should_keep_result(result, audio=audio, profile=profile))
