import unittest

from experiments.beam_search.long_window_eval import (
    EvalWindow,
    chunk_spans,
    decode_label,
    flag_text_quality,
    language_script_stats,
    markdown_summary,
)


class BeamLongWindowEvalTests(unittest.TestCase):
    def test_decode_label_names_greedy_and_beam(self):
        self.assertEqual(decode_label(None), "Greedy")
        self.assertEqual(decode_label(2), "Beam 2")

    def test_language_script_stats_counts_latin_and_cyrillic(self):
        stats = language_script_stats("Hello \u0431\u0430\u043d\u043a")

        self.assertEqual(stats["latin_letters"], 5)
        self.assertEqual(stats["cyrillic_letters"], 4)
        self.assertEqual(stats["dominant_script"], "mixed")

    def test_flag_text_quality_marks_language_drift_and_repetition(self):
        flags = flag_text_quality(
            "Intel. Intel. Intel. Intel. Intel.",
            expected_language="rus",
            rms=0.06,
        )

        self.assertIn("language-drift", flags)
        self.assertIn("repetition", flags)

    def test_flag_text_quality_marks_low_rms_text(self):
        flags = flag_text_quality(
            "This is a suspicious amount of words for a quiet audio window.",
            expected_language="eng",
            rms=0.001,
        )

        self.assertIn("low-rms-text", flags)

    def test_markdown_summary_has_rows_without_raw_transcript_text(self):
        windows = [
            EvalWindow(
                case_id="rus-long-start",
                session="2026-06-16_18-30-48",
                start_seconds=60.0,
                duration_seconds=120.0,
                expected_language="rus",
                note="Russian long call start",
            )
        ]
        results = [
            {
                "case_id": "rus-long-start",
                "decode": "Greedy",
                "elapsed_seconds": 12.0,
                "load_ratio": 0.1,
                "word_count": 100,
                "detected_language": "ru",
                "rms": 0.05,
                "chunk_count": 1,
                "flags": ["ok"],
                "text": "private transcript text",
            }
        ]

        summary = markdown_summary(windows, results)

        self.assertIn("| rus-long-start | Greedy |", summary)
        self.assertNotIn("private transcript text", summary)

    def test_markdown_summary_compares_each_beam_mode_to_greedy(self):
        windows = [
            EvalWindow(
                case_id="case-1",
                session="session",
                start_seconds=0.0,
                duration_seconds=60.0,
                expected_language="eng",
                note="note",
            )
        ]
        results = [
            {
                "case_id": "case-1",
                "decode": "Greedy",
                "beam_size": None,
                "elapsed_seconds": 10.0,
                "load_ratio": 0.1,
                "word_count": 100,
                "detected_language": "en",
                "rms": 0.05,
                "chunk_count": 1,
                "script": {"dominant_script": "latin", "latin_ratio": 1.0, "cyrillic_ratio": 0.0},
                "flags": ["ok"],
                "text": "private greedy text",
            },
            {
                "case_id": "case-1",
                "decode": "Beam 2",
                "beam_size": 2,
                "elapsed_seconds": 12.0,
                "load_ratio": 0.12,
                "word_count": 104,
                "detected_language": "en",
                "rms": 0.05,
                "chunk_count": 1,
                "script": {"dominant_script": "latin", "latin_ratio": 1.0, "cyrillic_ratio": 0.0},
                "flags": ["ok"],
                "text": "private beam text",
            },
            {
                "case_id": "case-1",
                "decode": "Beam 3",
                "beam_size": 3,
                "elapsed_seconds": 14.0,
                "load_ratio": 0.14,
                "word_count": 98,
                "detected_language": "en",
                "rms": 0.05,
                "chunk_count": 1,
                "script": {"dominant_script": "latin", "latin_ratio": 1.0, "cyrillic_ratio": 0.0},
                "flags": ["repetition"],
                "text": "private beam3 text",
            },
        ]

        summary = markdown_summary(windows, results)

        self.assertIn("| case-1 | Beam 2 | +4 | +0.020x | Greedy: ok; Beam 2: ok |", summary)
        self.assertIn(
            "| case-1 | Beam 3 | -2 | +0.040x | Greedy: ok; Beam 3: repetition |",
            summary,
        )

    def test_chunk_spans_use_overlap_until_window_end(self):
        spans = chunk_spans(40.0, chunk_seconds=15.0, overlap_seconds=4.0)

        self.assertEqual(spans, [
            (0.0, 15.0),
            (11.0, 26.0),
            (22.0, 37.0),
            (33.0, 40.0),
        ])


if __name__ == "__main__":
    unittest.main()
