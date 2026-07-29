import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from experiments.dictation_model_compare import (
    audio_file_case,
    discover_debug_cases,
    text_similarity,
    word_error_rate,
)


class DictationModelCompareTests(unittest.TestCase):
    def test_word_error_rate_counts_substitution(self):
        self.assertAlmostEqual(word_error_rate("okay now", "okay yes"), 0.5)

    def test_text_similarity_matches_identical_text(self):
        self.assertEqual(text_similarity("Okay.", "Okay."), 1.0)

    def test_discovers_debug_case_with_reference_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "case"
            folder.mkdir()
            self._write_wav(folder / "audio.wav")
            (folder / "reference.txt").write_text("Okay.", encoding="utf-8")
            (folder / "metadata.json").write_text(
                json.dumps({
                    "sample_rate": 16000,
                    "duration_seconds": 1.0,
                    "transcribe_kwargs": {"language": "en", "initial_prompt": "Use terms."},
                }),
                encoding="utf-8",
            )

            cases = discover_debug_cases(tmp)

        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].reference_text, "Okay.")
        self.assertEqual(cases[0].language, "en")
        self.assertEqual(cases[0].initial_prompt, "Use terms.")

    def test_audio_file_case_reads_sibling_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio_path = Path(tmp) / "audio.wav"
            self._write_wav(audio_path)
            (Path(tmp) / "reference.txt").write_text("Hello.", encoding="utf-8")

            case = audio_file_case(audio_path)

        self.assertEqual(case.name, "audio")
        self.assertEqual(case.reference_text, "Hello.")

    def _write_wav(self, path):
        audio = np.zeros(1600, dtype=np.int16)
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(audio.tobytes())


if __name__ == "__main__":
    unittest.main()
