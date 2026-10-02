import unittest

import numpy as np

from audio_mix import MonoAudioBuffer, mix_mono_audio


class AudioMixTests(unittest.TestCase):
    def test_mix_mono_audio_pads_shorter_stream_and_clips(self):
        primary = np.array([0.4, 0.7, -0.8], dtype=np.float32)
        secondary = np.array([0.5], dtype=np.float32)

        mixed = mix_mono_audio(primary, secondary)

        np.testing.assert_allclose(
            mixed,
            np.array([0.9, 0.7, -0.8], dtype=np.float32),
        )
        self.assertEqual(mixed.dtype, np.float32)

    def test_mix_mono_audio_clips_loud_sum(self):
        mixed = mix_mono_audio(
            np.array([0.8, -0.8], dtype=np.float32),
            np.array([0.7, -0.7], dtype=np.float32),
        )

        np.testing.assert_allclose(mixed, np.array([1.0, -1.0], dtype=np.float32))

    def test_mono_audio_buffer_returns_exact_length_with_zero_padding(self):
        buffer = MonoAudioBuffer()
        buffer.extend(np.array([0.1, 0.2], dtype=np.float32))
        buffer.extend(np.array([0.3], dtype=np.float32))

        first = buffer.take(2)
        second = buffer.take(3)

        np.testing.assert_allclose(first, np.array([0.1, 0.2], dtype=np.float32))
        np.testing.assert_allclose(second, np.array([0.3, 0.0, 0.0], dtype=np.float32))

    def test_buffer_stats_distinguish_real_silence_from_padding(self):
        buffer = MonoAudioBuffer()
        buffer.extend(np.zeros(2, dtype=np.float32))
        audio, available, filled = buffer.take_with_stats(4)
        np.testing.assert_array_equal(audio, np.zeros(4, dtype=np.float32))
        self.assertEqual((available, filled, buffer.samples), (2, 2, 0))

    def test_buffer_stats_preserve_partial_chunks_and_zero_length_reads(self):
        buffer = MonoAudioBuffer()
        buffer.extend(np.array([0.1, 0.2, 0.3], dtype=np.float32))
        empty, available, filled = buffer.take_with_stats(0)
        self.assertEqual((empty.size, available, filled, buffer.samples), (0, 3, 0, 3))
        first, available, filled = buffer.take_with_stats(1)
        np.testing.assert_allclose(first, [0.1])
        self.assertEqual((available, filled, buffer.samples), (3, 1, 2))
        np.testing.assert_allclose(buffer.take(3), [0.2, 0.3, 0.0])


if __name__ == "__main__":
    unittest.main()
