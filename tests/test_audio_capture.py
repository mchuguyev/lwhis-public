import unittest

import numpy as np

from audio_capture import downmix_to_mono, float32_to_int16_pcm, is_blackhole_device_name, preferred_input_channels


class AudioCaptureTests(unittest.TestCase):
    def test_downmix_mono_input(self):
        audio = np.array([[0.1], [0.2]], dtype=np.float32)
        mono = downmix_to_mono(audio)
        np.testing.assert_allclose(mono, np.array([0.1, 0.2], dtype=np.float32))

    def test_downmix_stereo_input(self):
        audio = np.array([[1.0, -1.0], [0.25, 0.75]], dtype=np.float32)
        mono = downmix_to_mono(audio)
        np.testing.assert_allclose(mono, np.array([0.0, 0.5], dtype=np.float32))

    def test_float32_to_int16_pcm_clips(self):
        audio = np.array([-2.0, -1.0, 0.0, 0.5, 2.0], dtype=np.float32)
        pcm = float32_to_int16_pcm(audio)
        self.assertEqual(pcm.dtype, np.int16)
        self.assertEqual(pcm.tolist(), [-32767, -32767, 0, 16383, 32767])

    def test_preferred_channels(self):
        self.assertEqual(preferred_input_channels({"max_input_channels": 0}), 1)
        self.assertEqual(preferred_input_channels({"max_input_channels": 1}), 1)
        self.assertEqual(preferred_input_channels({"max_input_channels": 2}), 2)
        self.assertEqual(preferred_input_channels({"max_input_channels": 18}), 2)

    def test_blackhole_detection(self):
        self.assertTrue(is_blackhole_device_name("BlackHole 2ch"))
        self.assertTrue(is_blackhole_device_name("My BlackHole Aggregate"))
        self.assertFalse(is_blackhole_device_name("MacBook Pro Microphone"))


if __name__ == "__main__":
    unittest.main()
