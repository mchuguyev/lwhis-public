import unittest

import whisper_backend


class WhisperBackendTests(unittest.TestCase):
    def test_backend_info_describes_current_backend(self):
        info = whisper_backend.backend_info()

        self.assertEqual(info.name, "mlx_whisper_beam")
        self.assertIn("mlx_whisper_beam", info.module_path)
        self.assertIsInstance(info.version, str)

    def test_beam_search_is_available_with_vendored_backend(self):
        self.assertTrue(whisper_backend.beam_search_available())
        self.assertTrue(whisper_backend.backend_info().beam_search_available)

    def test_transcribe_delegates_to_installed_backend(self):
        self.assertTrue(callable(whisper_backend.transcribe))


if __name__ == "__main__":
    unittest.main()
