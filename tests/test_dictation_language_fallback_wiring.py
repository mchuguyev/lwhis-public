import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

from asr_prompt import build_initial_prompt
from dictation_language import DICTATION_LANGUAGE_ENGLISH, DICTATION_LANGUAGE_ENGLISH_RUSSIAN


ROOT = Path(__file__).resolve().parents[1]


class DictationLanguageFallbackWiringTests(unittest.TestCase):
    def current_initial_prompt(self, language_mode, *, prompt_style=None):
        tree = ast.parse((ROOT / "dictation_app.py").read_text())
        style = next(node.value.value for node in tree.body
                     if isinstance(node, ast.Assign)
                     and any(isinstance(target, ast.Name) and target.id == "DICTATION_MIXED_PROMPT_STYLE"
                             for target in node.targets))
        method = next(node for node in ast.walk(tree)
                      if isinstance(node, ast.FunctionDef) and node.name == "_current_initial_prompt")
        namespace = {
            "DICTATION_LANGUAGE_ENGLISH": DICTATION_LANGUAGE_ENGLISH,
            "DICTATION_LANGUAGE_ENGLISH_RUSSIAN": DICTATION_LANGUAGE_ENGLISH_RUSSIAN,
            "DICTATION_MIXED_PROMPT_STYLE": prompt_style or style,
            "build_initial_prompt": build_initial_prompt,
        }
        exec(compile(ast.Module(body=[method], type_ignores=[]), "dictation_app.py", "exec"), namespace)
        app = SimpleNamespace(_prompt_glossary_terms=["AWS", "GCP"])
        return namespace["_current_initial_prompt"](app, language_mode=language_mode)

    def test_mixed_language_defaults_to_period_separated_terms(self):
        # The local Dictation trial intentionally leaves Live's prompt unchanged.
        self.assertEqual(self.current_initial_prompt(DICTATION_LANGUAGE_ENGLISH_RUSSIAN), "AWS. GCP.")

    def test_english_only_prompt_is_unchanged_by_mixed_language_trial(self):
        self.assertEqual(self.current_initial_prompt(DICTATION_LANGUAGE_ENGLISH),
                         "Use these domain terms when appropriate: AWS, GCP.")

    def test_mixed_prompt_trial_can_be_reverted_to_comma_list(self):
        self.assertEqual(self.current_initial_prompt(DICTATION_LANGUAGE_ENGLISH_RUSSIAN, prompt_style="terms"),
                         "AWS, GCP")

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
        self.assertIn("density_result = filter_unsupported_transcript_segments(", source)
        self.assertIn("tail_trim = trim_repeated_transcript_tail(density_result.get(", source)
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
