import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class DictationLanguageFallbackWiringTests(unittest.TestCase):
    def test_transcribe_trims_audio_before_asr(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn("audio_preparation = prepare_dictation_audio_for_asr(", source)
        self.assertIn("audio_trim = audio_preparation.trim", source)
        self.assertIn("audio = audio_trim.audio", source)
        self.assertIn('"audio_trim": json_safe(audio_trim)', source)
        self.assertIn('"asr_audio_metrics": json_safe(asr_audio_metrics)', source)

    def test_transcribe_cleans_text_before_insert(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn("tail_trim = trim_repeated_transcript_tail(text)", source)
        self.assertIn("self._clean_transcribed_text(raw_text)", source)
        self.assertIn("glossary_corrections", source)
        self.assertIn('"transcript_cleanup": json_safe(transcript_cleanup)', source)
        self.assertIn('"glossary_corrections": json_safe(glossary_corrections)', source)

    def test_transcribe_uses_mixed_language_fallback_before_final_drop(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn("fallback_language = dictation_fallback_asr_language(", source)
        self.assertIn("language_override=fallback_language", source)
        self.assertIn('"language_fallback": json_safe(fallback_metadata)', source)
        self.assertIn("language fallback inserted", source)


if __name__ == "__main__":
    unittest.main()
