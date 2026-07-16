import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class DictationLanguageFallbackWiringTests(unittest.TestCase):
    def test_transcribe_uses_mixed_language_fallback_before_final_drop(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn("fallback_language = dictation_fallback_asr_language(", source)
        self.assertIn("language_override=fallback_language", source)
        self.assertIn('"language_fallback": json_safe(fallback_metadata)', source)
        self.assertIn("language fallback inserted", source)


if __name__ == "__main__":
    unittest.main()
