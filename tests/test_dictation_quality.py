import unittest

from dictation_quality import (
    DICTATION_MODEL_KEY,
    DICTATION_DECODE_MODE,
    dictation_transcribe_request,
    dictation_decode_label,
    dictation_transcribe_kwargs,
)
from asr_models import DEFAULT_MODEL_KEY


class DictationQualityTests(unittest.TestCase):
    def test_dictation_uses_default_full_quality_model(self):
        self.assertEqual(DICTATION_MODEL_KEY, DEFAULT_MODEL_KEY)

    def test_dictation_uses_beam_3_when_available(self):
        kwargs = dictation_transcribe_kwargs(beam_available=True)

        self.assertEqual(kwargs["beam_size"], 3)
        self.assertEqual(kwargs["temperature"], 0.0)
        self.assertIsNone(kwargs["initial_prompt"])
        self.assertIsNone(kwargs["language"])
        self.assertFalse(kwargs["condition_on_previous_text"])
        self.assertEqual(dictation_decode_label(beam_available=True), "Beam 3")

    def test_dictation_uses_supplied_active_glossary_prompt(self):
        kwargs = dictation_transcribe_kwargs(
            beam_available=True,
            initial_prompt="ASR glossary: Claude Code, BlackHole 2ch.",
        )

        self.assertEqual(kwargs["initial_prompt"], "ASR glossary: Claude Code, BlackHole 2ch.")

    def test_dictation_builds_high_priority_asr_request(self):
        from asr import ASR_PRIORITY_HIGH, TranscribeRequest

        audio = object()

        request = dictation_transcribe_request(
            audio,
            model_repo="repo",
            sample_rate=16000,
            initial_prompt="ASR glossary: Claude Code.",
        )

        self.assertIsInstance(request, TranscribeRequest)
        self.assertIs(request.audio, audio)
        self.assertEqual(request.model_repo, "repo")
        self.assertEqual(request.sample_rate, 16000)
        self.assertIsNone(request.language)
        self.assertEqual(request.decode_mode, DICTATION_DECODE_MODE)
        self.assertEqual(request.initial_prompt, "ASR glossary: Claude Code.")
        self.assertEqual(request.priority, ASR_PRIORITY_HIGH)
        self.assertEqual(request.options["temperature"], 0.0)
        self.assertFalse(request.options["condition_on_previous_text"])
        self.assertNotIn("beam_size", request.options)

    def test_dictation_falls_back_to_greedy_without_beam(self):
        kwargs = dictation_transcribe_kwargs(beam_available=False)

        self.assertNotIn("beam_size", kwargs)
        self.assertEqual(kwargs["temperature"], 0.0)
        self.assertEqual(dictation_decode_label(beam_available=False), "Greedy (Beam unavailable)")


if __name__ == "__main__":
    unittest.main()
