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

        self.assertIn("segment_trim = trim_trailing_unsupported_segment(", source)
        self.assertIn("tail_trim = trim_repeated_transcript_tail(segment_trim.text)", source)
        self.assertIn("self._clean_transcribed_text(", source)
        self.assertIn('"trailing_segment"', source)
        self.assertIn("glossary_corrections", source)
        self.assertIn('"transcript_cleanup": json_safe(transcript_cleanup)', source)
        self.assertIn('"glossary_corrections": json_safe(glossary_corrections)', source)

    def test_transcribe_uses_mixed_language_fallback_before_final_drop(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn("fallback_language = dictation_fallback_asr_language(", source)
        self.assertIn("language_override=fallback_language", source)
        self.assertIn('"language_fallback": json_safe(fallback_metadata)', source)
        self.assertIn("language fallback inserted", source)

    def test_transcribe_uses_short_fast_profile_with_quality_fallback(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn("transcription_profile = dictation_transcribe_profile(", source)
        self.assertIn('audio_metrics["audio_duration_seconds"]', source)
        self.assertIn("profile=transcription_profile", source)
        self.assertIn("DICTATION_TRANSCRIBE_PROFILE_QUALITY", source)
        self.assertIn("short fast quality fallback starting", source)
        self.assertIn("transcription_profile=transcription_profile", source)
        self.assertIn("animated=complete_processing_hud", source)
        self.assertIn("should_show_done = complete_processing_hud", source)

    def test_mixed_language_uses_terms_only_prompt(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn("DICTATION_LANGUAGE_ENGLISH_RUSSIAN", source)
        self.assertIn('if language_mode == DICTATION_LANGUAGE_ENGLISH_RUSSIAN', source)
        self.assertIn('prompt_style == "terms"', (ROOT / "asr_prompt.py").read_text())
        self.assertIn(
            "initial_prompt = self._current_initial_prompt(language_mode=language_mode)",
            source,
        )


if __name__ == "__main__":
    unittest.main()
