import unittest

import numpy as np

from asr_audio_filter import (
    ASR_AUDIO_PROFILE_DICTATION,
    ASR_AUDIO_PROFILE_LIVE,
    has_sufficient_speech_activity,
)


class ASRAudioFilterTests(unittest.TestCase):
    def test_live_profile_rejects_sparse_tail_activity(self):
        audio = np.zeros(16000 * 4, dtype=np.float32)
        t = np.arange(16000, dtype=np.float32) / 16000.0
        audio[-16000:] = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32) * 0.04

        self.assertFalse(
            has_sufficient_speech_activity(
                audio,
                sample_rate=16000,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )
        )

    def test_dictation_profile_keeps_short_speech_band_utterance(self):
        audio = np.zeros(16000 * 4, dtype=np.float32)
        t = np.arange(16000, dtype=np.float32) / 16000.0
        audio[-16000:] = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32) * 0.04

        self.assertTrue(
            has_sufficient_speech_activity(
                audio,
                sample_rate=16000,
                profile=ASR_AUDIO_PROFILE_DICTATION,
            )
        )

    def test_profiles_reject_low_frequency_non_speech_noise(self):
        t = np.arange(16000 * 4, dtype=np.float32) / 16000.0
        audio = np.sin(2.0 * np.pi * 80.0 * t).astype(np.float32) * 0.05

        self.assertFalse(
            has_sufficient_speech_activity(
                audio,
                sample_rate=16000,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )
        )
        self.assertFalse(
            has_sufficient_speech_activity(
                audio,
                sample_rate=16000,
                profile=ASR_AUDIO_PROFILE_DICTATION,
            )
        )


if __name__ == "__main__":
    unittest.main()
