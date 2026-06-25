import unittest

from transcript_format import format_live_segment_lines, split_transcript_sentences


class TranscriptFormatTests(unittest.TestCase):
    def test_split_transcript_sentences(self):
        self.assertEqual(
            split_transcript_sentences("Hello world. How are you? Fine!"),
            ["Hello world.", "How are you?", "Fine!"],
        )

    def test_format_live_segment_lines_splits_each_segment(self):
        segments = [
            {"text": "Hello world. How are you?"},
            {"speaker": "Speaker 1", "text": "Fine."},
        ]
        self.assertEqual(
            format_live_segment_lines(segments),
            ["Hello world.", "How are you?", "Speaker 1: Fine."],
        )

    def test_format_live_segment_lines_joins_chunks_until_sentence_boundary(self):
        segments = [
            {"text": "Hello"},
            {"text": "world. Next"},
            {"text": "sentence continues"},
            {"text": "and ends."},
        ]
        self.assertEqual(
            format_live_segment_lines(segments),
            ["Hello world.", "Next sentence continues and ends."],
        )

    def test_format_live_segment_lines_flushes_tail_before_speaker_changes(self):
        segments = [
            {"speaker": "Speaker 1", "text": "Unfinished thought"},
            {"speaker": "Speaker 2", "text": "Different speaker."},
        ]
        self.assertEqual(
            format_live_segment_lines(segments),
            ["Speaker 1: Unfinished thought", "Speaker 2: Different speaker."],
        )


if __name__ == "__main__":
    unittest.main()
