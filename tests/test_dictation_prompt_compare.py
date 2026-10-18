import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
import wave

import numpy as np

from asr import ASR_PRIORITY_BULK
from experiments.dictation_model_compare import word_error_rate
from experiments.dictation_prompt_compare import (
    build_request, load_case, prompt_variant, result_row, run_comparison, text_metrics,
)


class DictationPromptCompareTests(unittest.TestCase):
    def make_case(self, folder):
        audio = np.arange(100, dtype=np.int16)
        with wave.open(str(folder / "audio.wav"), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(audio.tobytes())
        metadata = {
            "sample_rate": 16000, "model_key": "turbo",
            "audio_trim": {"start_sample": 10, "end_sample": 90, "original_samples": 100},
            "primary": {"request_kwargs": {
                "language": None, "initial_prompt": "AWS, GCP", "beam_size": 3,
                "temperature": 0.0, "condition_on_previous_text": True,
                "word_timestamps": True, "hallucination_silence_threshold": 1.0,
            }, "result": {"text": "Please compare these words"}},
        }
        (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        return load_case(folder)

    def client(self):
        client = Mock()
        client.health.return_value = {"scheduler": {"running": False, "pending": 0, "closed": False},
                                      "runtime": {"revision": "test", "pid": 1}}
        client.transcribe.return_value = {"text": "Please compare these words.",
                                           "_server_timing": {"processing_seconds": 0.1}}
        return client

    def test_prompt_variants_preserve_terms(self):
        self.assertEqual(prompt_variant("AWS, GCP", "baseline"), "AWS, GCP")
        self.assertEqual(prompt_variant("AWS, GCP", "period_prompt"), "AWS, GCP.")
        self.assertEqual(prompt_variant("AWS, GCP", "sentence_terms"), "AWS. GCP.")
        self.assertIsNone(prompt_variant("AWS, GCP", "no_prompt"))
        self.assertIsNone(prompt_variant(None, "period_prompt"))
        with self.assertRaises(ValueError):
            prompt_variant("AWS", "unknown")

    def test_replays_saved_trim_and_settings_without_mutating_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = self.make_case(Path(tmp))
            request = build_request(case, "period_prompt")
            np.testing.assert_array_equal(request.audio, np.arange(10, 90, dtype=np.float32) / 32768)
            self.assertEqual(request.decode_mode, "beam-3")
            self.assertEqual(request.priority, ASR_PRIORITY_BULK)
            self.assertIsNone(request.language)
            self.assertTrue(request.options["word_timestamps"])
            self.assertTrue(request.options["condition_on_previous_text"])
            self.assertEqual(case["metadata"]["primary"]["request_kwargs"]["initial_prompt"], "AWS, GCP")
            self.assertEqual(case["metadata"]["primary"]["request_kwargs"]["beam_size"], 3)

    def test_invalid_trim_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            case = self.make_case(folder)
            case["metadata"]["audio_trim"]["end_sample"] = 101
            (folder / "metadata.json").write_text(json.dumps(case["metadata"]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid saved trim"):
                load_case(folder)

    def test_short_fast_options_remain_greedy(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = self.make_case(Path(tmp))
            options = case["metadata"]["primary"]["request_kwargs"]
            options.pop("beam_size")
            options["word_timestamps"] = False
            request = build_request(case, "baseline")
            self.assertEqual(request.decode_mode, "greedy")
            self.assertFalse(request.options["word_timestamps"])

    def test_unsupported_beam_rejected_instead_of_silently_changing_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = self.make_case(Path(tmp))
            case["metadata"]["primary"]["request_kwargs"]["beam_size"] = 4
            with self.assertRaisesRegex(ValueError, "Unsupported saved beam"):
                build_request(case, "baseline")

    def test_unicode_word_comparison_does_not_ignore_russian(self):
        self.assertEqual(word_error_rate("\u0434\u0430 \u043d\u0435\u0442", "\u0434\u0430 \u0434\u0430"), 0.5)
        self.assertEqual(word_error_rate("Don't change AWS.", "Don't change AWS!"), 0)

    def test_metrics_flag_repetition_without_claiming_accuracy(self):
        metrics = text_metrics("Please compare these words. Please compare these words.")
        self.assertEqual(metrics["repeated_tail_words_review_flag"], 4)
        self.assertEqual(metrics["max_words_between_sentence_marks"], 4)
        self.assertEqual(metrics["periods"], 2)
        self.assertEqual(text_metrics("")["words"], 0)

    def test_saved_output_is_not_a_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = self.make_case(Path(tmp))
            row = result_row(case, "baseline", 1, build_request(case, "baseline"), {"text": "Different"}, 0.1)
            self.assertNotIn("reference_word_error_rate", row)
            (Path(tmp) / "reference.txt").write_text("Different", encoding="utf-8")
            case = load_case(Path(tmp))
            row = result_row(case, "baseline", 1, build_request(case, "baseline"), {"text": "Different"}, 0.1)
            self.assertEqual(row["reference_word_error_rate"], 0)

    def test_comparison_reverses_order_and_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = self.make_case(Path(tmp))
            output = Path(tmp) / "report.json"
            payload = run_comparison([case], variants=("baseline", "period_prompt"), repeats=2,
                                     output=output, client=self.client())
            self.assertTrue(payload["complete"])
            self.assertEqual([row["variant"] for row in payload["results"]],
                             ["baseline", "period_prompt", "period_prompt", "baseline"])
            self.assertEqual(json.loads(output.read_text()), payload)

    def test_busy_server_does_not_receive_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = self.make_case(Path(tmp))
            client = self.client()
            client.health.return_value["scheduler"]["running"] = True
            output = Path(tmp) / "report.json"
            with self.assertRaisesRegex(RuntimeError, "ASR is busy"):
                run_comparison([case], variants=("baseline",), repeats=1, output=output, client=client)
            client.transcribe.assert_not_called()
            report = json.loads(output.read_text())
            self.assertFalse(report["complete"])
            self.assertIn("error", report)

    def test_existing_report_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = self.make_case(Path(tmp))
            output = Path(tmp) / "report.json"
            output.write_text("existing", encoding="utf-8")
            client = self.client()
            with self.assertRaises(FileExistsError):
                run_comparison([case], variants=("baseline",), repeats=1, output=output, client=client)
            self.assertEqual(output.read_text(), "existing")
            client.transcribe.assert_not_called()

    def test_server_restart_stops_comparison_with_partial_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = self.make_case(Path(tmp))
            client = self.client()
            health = client.health.return_value
            client.health.side_effect = [health, {**health, "runtime": {"pid": 2}}]
            output = Path(tmp) / "report.json"
            with self.assertRaisesRegex(RuntimeError, "ASR restarted"):
                run_comparison([case], variants=("baseline", "period_prompt"), repeats=1,
                               output=output, client=client)
            self.assertEqual(client.transcribe.call_count, 1)
            report = json.loads(output.read_text())
            self.assertFalse(report["complete"])
            self.assertEqual(len(report["results"]), 1)

    def test_partial_results_survive_inference_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = self.make_case(Path(tmp))
            client = self.client()
            client.transcribe.side_effect = [client.transcribe.return_value, RuntimeError("inference failed")]
            output = Path(tmp) / "report.json"
            with self.assertRaisesRegex(RuntimeError, "inference failed"):
                run_comparison([case], variants=("baseline", "period_prompt"), repeats=1,
                               output=output, client=client)
            report = json.loads(output.read_text())
            self.assertFalse(report["complete"])
            self.assertEqual(len(report["results"]), 1)


if __name__ == "__main__":
    unittest.main()
