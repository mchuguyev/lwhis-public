import unittest

import numpy as np

from asr_audio_filter import (
    result_after_segment_trim,
    trailing_transcript_segment_trim_metadata,
    trim_trailing_unsupported_segment,
    filter_unsupported_transcript_segments,
    should_keep_result,
    ASR_AUDIO_PROFILE_DICTATION,
    ASR_AUDIO_PROFILE_LIVE,
)


def supported_audio_with_silent_tail():
    audio = np.zeros(16000 * 4, dtype=np.float32)
    t = np.arange(16000 * 2, dtype=np.float32) / 16000.0
    audio[:t.size] = np.sin(2.0 * np.pi * 440.0 * t) * 0.04
    return audio


def transcript_with_bad_tail(**tail_overrides):
    spoken = {"start": 0.0, "end": 2.0, "text": "Actual spoken text.",
              "no_speech_prob": 0.01, "compression_ratio": 1.0}
    tail = {"start": 3.0, "end": 3.5, "text": "Phantom generated words.",
            "no_speech_prob": 0.99, "compression_ratio": 4.0}
    tail.update(tail_overrides)
    return {"text": spoken["text"] + " " + tail["text"], "language": "en",
            "segments": [spoken, tail]}


class ASRSegmentCleanupTests(unittest.TestCase):
    def test_same_words_are_kept_with_speech_and_rejected_with_silence(self):
        audio = supported_audio_with_silent_tail()[:32000]
        for profile in (ASR_AUDIO_PROFILE_DICTATION, ASR_AUDIO_PROFILE_LIVE):
            for text in ("Thanks for watching.", "To be continued.",
                         "Subtitles by the Amara.org community", "ProductName GlossaryTerm"):
                with self.subTest(profile=profile, text=text):
                    result = {"text": text, "segments": [{"start": 0.0, "end": 2.0,
                              "text": text, "no_speech_prob": 0.01}]}
                    self.assertTrue(should_keep_result(result, audio=audio, profile=profile))
                    self.assertFalse(should_keep_result(result, audio=np.zeros_like(audio), profile=profile))
                    result["segments"][0]["no_speech_prob"] = 0.99
                    self.assertFalse(should_keep_result(result, audio=audio, profile=profile))

    def test_all_consecutive_silent_tail_segments_are_removed(self):
        result = transcript_with_bad_tail(compression_ratio=1.0)
        result["segments"].append({"start": 3.5, "end": 3.8, "text": "Another generated tail."})
        result["text"] += " Another generated tail."
        trim = trim_trailing_unsupported_segment(result, audio=supported_audio_with_silent_tail())
        self.assertEqual(trim.text, "Actual spoken text.")
        self.assertEqual(trim.removed_segment_indices, (1, 2))

    def test_collapsed_tail_timestamp_is_removed_only_in_silent_neighborhood(self):
        audio = supported_audio_with_silent_tail()
        silent = transcript_with_bad_tail(start=3.0, end=3.0)
        supported = transcript_with_bad_tail(start=1.0, end=1.0)
        self.assertTrue(trim_trailing_unsupported_segment(silent, audio=audio).trimmed)
        self.assertFalse(trim_trailing_unsupported_segment(supported, audio=audio).trimmed)

    def test_continuous_stream_filter_removes_silent_middle_segment(self):
        result = transcript_with_bad_tail(compression_ratio=1.0)
        audio = np.concatenate([supported_audio_with_silent_tail(), supported_audio_with_silent_tail()[:32000]])
        result["segments"].append({"start": 4.0, "end": 6.0, "text": "Next actual speaker."})
        result["text"] += " Next actual speaker."
        clean = filter_unsupported_transcript_segments(result, audio=audio)
        self.assertEqual(clean["text"], "Actual spoken text. Next actual speaker.")
        self.assertEqual(len(clean["segments"]), 2)
        self.assertEqual(clean["segments"][1]["start"], 4.0)
        self.assertEqual(len(result["segments"]), 3)

    def test_dictation_tail_filter_preserves_interior_text(self):
        result = transcript_with_bad_tail(compression_ratio=1.0)
        audio = np.concatenate([supported_audio_with_silent_tail(), supported_audio_with_silent_tail()[:32000]])
        result["segments"].append({"start": 4.0, "end": 6.0, "text": "Next actual speaker."})
        result["text"] += " Next actual speaker."
        self.assertFalse(trim_trailing_unsupported_segment(result, audio=audio).trimmed)

    def test_unaligned_aggregate_text_is_preserved(self):
        result = transcript_with_bad_tail()
        result["text"] = "Unmapped text. " + result["text"]
        self.assertEqual(filter_unsupported_transcript_segments(result, audio=supported_audio_with_silent_tail()), result)

    def test_missing_audio_and_invalid_timestamps_do_not_remove_text(self):
        result = transcript_with_bad_tail()
        self.assertEqual(filter_unsupported_transcript_segments(result), result)
        for timestamp in (None, float("nan"), -1.0):
            result = transcript_with_bad_tail(start=timestamp)
            self.assertEqual(filter_unsupported_transcript_segments(result, audio=supported_audio_with_silent_tail()), result)

    def test_text_and_segments_are_trimmed_together_without_mutating_raw_result(self):
        result = transcript_with_bad_tail()
        trim = trim_trailing_unsupported_segment(result, audio=supported_audio_with_silent_tail())
        clean = result_after_segment_trim(result, trailing_transcript_segment_trim_metadata(trim), text=trim.text)
        self.assertTrue(trim.trimmed)
        self.assertEqual(clean["text"], "Actual spoken text.")
        self.assertEqual(clean["segments"], result["segments"][:1])
        self.assertEqual(len(result["segments"]), 2)
        self.assertIn("Phantom", result["text"])

    def test_retained_segment_metadata_is_preserved(self):
        result = transcript_with_bad_tail()
        result["segments"][0]["compression_ratio"] = 4.0
        trim = trim_trailing_unsupported_segment(result, audio=supported_audio_with_silent_tail())
        clean = result_after_segment_trim(result, trailing_transcript_segment_trim_metadata(trim), text=trim.text)
        self.assertEqual(clean["segments"][0]["compression_ratio"], 4.0)
