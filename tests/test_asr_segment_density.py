import copy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from lwhis_common import asr_audio_filter as filters
from dictation_debug import dictation_rejection_reason
from dictation_quality import dictation_result_keep_decision
from tests import test_dictation_session as sessions


RATE = 16000


def tone(seconds):
    t = np.arange(round(seconds * RATE), dtype=np.float32) / RATE
    return (0.04 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def density_case(position="tail", *, duration=0.2, active_seconds=None, text="Additional words."):
    if active_seconds is None:
        active_seconds = duration
    suspect_audio = np.zeros(round(duration * RATE), dtype=np.float32)
    active = tone(active_seconds)
    suspect_audio[:len(active)] = active
    bad = {"text": text, "start": 0.0, "end": duration, "no_speech_prob": 0.01}
    spoken = {"text": "Keep these spoken words.", "start": 0.0, "end": 2.0,
              "compression_ratio": 1.0, "no_speech_prob": 0.01}
    if position == "head":
        spoken.update(start=duration, end=duration + 2.0)
        segments, chunks = [bad, spoken], [suspect_audio, tone(2)]
    else:
        bad.update(start=2.0, end=2.0 + duration)
        segments, chunks = [spoken, bad], [tone(2), suspect_audio]
        if position == "middle":
            segments.append({"text": "More actual speech.", "start": 2.0 + duration,
                             "end": 4.0 + duration, "no_speech_prob": 0.01})
            chunks.append(tone(2))
    result = {"text": " ".join(s["text"] for s in segments), "segments": segments, "language": "en"}
    return np.concatenate(chunks), result


def clean_dictation(app, result, audio):
    method = sessions.app_method("_clean_transcribed_text", {
        **vars(filters), "SAMPLE_RATE": RATE,
        "apply_glossary_corrections": lambda text, _: SimpleNamespace(text=text, corrections=()),
    })
    return method(app, result["text"], result=result, audio=audio)


class SegmentDensityTests(unittest.TestCase):
    def test_weak_dense_segments_removed_in_any_position_and_profile(self):
        for profile in ("dictation", "live"):
            for position in ("head", "middle", "tail"):
                for density_only in (False, True):
                    with self.subTest(profile=profile, position=position, density_only=density_only):
                        audio, result = density_case(position)
                        before = copy.deepcopy(result)
                        clean = filters.filter_unsupported_transcript_segments(
                            result, audio=audio, profile=profile, density_only=density_only,
                        )
                        self.assertNotIn("Additional", clean["text"])
                        self.assertEqual(clean["text"], " ".join(s["text"] for s in clean["segments"]))
                        self.assertEqual(result, before)
                        self.assertTrue(clean["_segment_cleanup"]["trimmed"])
                        self.assertEqual(clean["_segment_cleanup"]["density_removed_segment_indices"],
                                         [0 if position == "head" else 1])

    def test_no_special_half_second_duration_limit(self):
        text = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen"
        audio, result = density_case(duration=2.4, active_seconds=0.25, text=text)
        for profile in ("dictation", "live"):
            clean = filters.filter_unsupported_transcript_segments(result, audio=audio, profile=profile)
            self.assertEqual(clean["text"], "Keep these spoken words.")

    def test_fast_speech_with_sufficient_acoustic_support_is_preserved(self):
        for duration, text in ((1.0, "one two three four five six seven"),
                               (2.0, "one two three four five six seven eight nine ten eleven twelve thirteen")):
            audio, result = density_case(duration=duration, text=text)
            for profile in ("dictation", "live"):
                self.assertIs(filters.filter_unsupported_transcript_segments(
                    result, audio=audio, profile=profile), result)

    def test_single_word_and_density_at_limit_are_preserved(self):
        for duration, text in ((0.06, "Yes."), (0.5, "All right then."),
                               (0.2, "Yes.")):
            audio, result = density_case(duration=duration, text=text)
            self.assertIs(filters.filter_unsupported_transcript_segments(result, audio=audio), result)

    def test_missing_audio_or_unmapped_text_cannot_remove_words(self):
        audio, result = density_case()
        self.assertIs(filters.filter_unsupported_transcript_segments(result), result)
        for text in ("Unmapped prefix. " + result["text"], result["text"] + " Extra."):
            source = dict(result, text=text)
            self.assertIs(filters.filter_unsupported_transcript_segments(source, audio=audio), source)

    def test_missing_segment_metadata_keeps_aggregate_text_without_audio_scan(self):
        result = {"text": "All right."}
        with patch.object(filters, "speech_activity_seconds", side_effect=AssertionError("extra audio scan")):
            self.assertIs(filters.filter_unsupported_transcript_segments(
                result, audio=tone(0.5), density_only=True), result)

    def test_same_russian_words_are_kept_when_audio_supports_them(self):
        text = "\u041f\u0440\u043e\u0434\u043e\u043b\u0436\u0435\u043d\u0438\u0435 \u0441\u043b\u0435\u0434\u0443\u0435\u0442..."
        for duration, removed in ((0.2, True), (1.0, False)):
            audio, result = density_case(text=text, duration=duration)
            clean = filters.filter_unsupported_transcript_segments(result, audio=audio)
            self.assertEqual(text not in clean["text"], removed)

    def test_invalid_collapsed_overlapping_and_out_of_range_timing_is_preserved(self):
        for timing in ({"start": None}, {"start": float("nan")}, {"end": float("inf")},
                       {"start": -1.0}, {"end": 1.9}, {"end": 2.0},
                       {"start": 1.99}, {"end": 2.3}):
            with self.subTest(timing=timing):
                audio, result = density_case()
                result["segments"][-1].update(timing)
                self.assertIs(filters.filter_unsupported_transcript_segments(
                    result, audio=audio, density_only=True), result)

    def test_next_segment_overlap_and_missing_neighbor_timing_are_preserved(self):
        for position, index, timing in (("head", 1, {"start": 0.1}),
                                        ("tail", 0, {"end": None}),
                                        ("tail", 0, {"end": 2.1})):
            audio, result = density_case(position)
            result["segments"][index].update(timing)
            self.assertIs(filters.filter_unsupported_transcript_segments(
                result, audio=audio, density_only=True), result)

    def test_word_alignment_conflicts_preserve_text(self):
        for words in (
            [{"word": "Additional", "start": 2.0, "end": 2.0}],
            [{"word": "Additional", "start": 1.9, "end": 2.1}],
            [{"word": "Additional", "start": 2.0, "end": 2.4}],
            [{"word": "Additional", "start": None, "end": 2.1}],
            [{"word": "Additional", "start": 2.0, "end": 2.12},
             {"word": "words", "start": 2.1, "end": 2.2}],
        ):
            audio, result = density_case()
            result["segments"][-1]["words"] = words
            self.assertIs(filters.filter_unsupported_transcript_segments(
                result, audio=audio, density_only=True), result)

    def test_valid_word_alignment_does_not_hide_excessive_density(self):
        audio, result = density_case()
        result["segments"][-1]["words"] = [
            {"word": "Additional", "start": 2.0, "end": 2.06, "probability": 0.73},
            {"word": "words", "start": 2.06, "end": 2.2, "probability": 0.91},
        ]
        clean = filters.filter_unsupported_transcript_segments(result, audio=audio)
        self.assertEqual(clean["text"], "Keep these spoken words.")

    def test_zero_duration_on_silence_still_uses_existing_silence_guard(self):
        audio, result = density_case()
        audio[-3200:] = 0
        result["segments"][-1].update(start=2.15, end=2.15)
        self.assertIs(filters.filter_unsupported_transcript_segments(
            result, audio=audio, density_only=True), result)
        clean = filters.filter_unsupported_transcript_segments(result, audio=audio)
        self.assertEqual(clean["text"], "Keep these spoken words.")

    def test_dictation_does_not_scan_audio_for_ordinary_segments(self):
        audio, result = density_case(duration=1.0)
        with patch.object(filters, "speech_activity_seconds", side_effect=AssertionError("extra audio scan")):
            self.assertIs(filters.filter_unsupported_transcript_segments(
                result, audio=audio, density_only=True), result)

    def test_each_candidate_is_scanned_once_and_live_does_not_rescan(self):
        audio, result = density_case()
        for density_only, expected in ((True, 1), (False, 2)):
            with patch.object(filters, "speech_activity_seconds", wraps=filters.speech_activity_seconds) as scan:
                filters.filter_unsupported_transcript_segments(result, audio=audio, density_only=density_only)
                self.assertEqual(scan.call_count, expected)


class DictationDensityIntegrationTests(unittest.TestCase):
    def test_silent_tail_then_density_cleanup_preserves_original_index_mapping(self):
        audio, result = density_case("middle")
        result["segments"][1]["compression_ratio"] = 4.0
        result["segments"].append({"start": 4.2, "end": 5.2, "text": "Silent tail.",
                                   "compression_ratio": 4.0})
        result["text"] += " Silent tail."
        audio = np.concatenate([audio, np.zeros(RATE, dtype=np.float32)])
        app = SimpleNamespace(_log=Mock(), _prompt_glossary_terms=())
        text, _, cleanup = clean_dictation(app, result, audio)
        self.assertEqual(text, "Keep these spoken words. More actual speech.")
        self.assertEqual(cleanup["segment_filter"]["removed_segment_indices"], [1])
        self.assertEqual(cleanup["trailing_segment"]["removed_segment_indices"], [3])
        self.assertTrue(dictation_result_keep_decision(
            result, text=text, audio=audio, transcript_cleanup=cleanup).keep)
        reason = dictation_rejection_reason(result, text=text, audio=audio, sample_rate=RATE,
                                           allowed_languages={"en"}, transcript_cleanup=cleanup)
        self.assertNotEqual(reason, "high_compression_ratio")
        result["segments"][0]["compression_ratio"] = 4.0
        self.assertFalse(dictation_result_keep_decision(
            result, text=text, audio=audio, transcript_cleanup=cleanup).keep)
        self.assertEqual(dictation_rejection_reason(
            result, text=text, audio=audio, sample_rate=RATE, allowed_languages={"en"},
            transcript_cleanup=cleanup), "high_compression_ratio")

    def test_existing_upstream_cleanup_metadata_is_not_applied_twice(self):
        audio, result = density_case()
        filtered = filters.filter_unsupported_transcript_segments(result, audio=audio)
        app = SimpleNamespace(_log=Mock(), _prompt_glossary_terms=())
        text, _, cleanup = clean_dictation(app, filtered, audio)
        self.assertEqual(cleanup["segment_filter"], {})
        self.assertEqual(text, "Keep these spoken words.")
        self.assertTrue(dictation_result_keep_decision(
            filtered, text=text, audio=audio, transcript_cleanup=cleanup).keep)

    def test_actual_primary_and_retry_paths_paste_clean_text_before_hud(self):
        for retry in (False, True):
            audio, result = density_case()
            responses = [{"text": ".", "language": "en"}, result] if retry else [result]
            events = []
            replies = iter(responses)

            def decode_result(_request):
                events.append("asr")
                return next(replies)

            decode = Mock(side_effect=decode_result)
            app, namespace = sessions.DictationSessionTests()._processing_app(decode)
            app._frames = [audio.reshape(-1, 1)]
            app._prompt_glossary_terms = ()
            app._clean_transcribed_text = lambda text, **kwargs: clean_dictation(
                app, kwargs["result"], kwargs["audio"])
            app._insert.side_effect = lambda text: events.append("paste") or True
            app._dictation_feedback.hide_processing.side_effect = lambda **kwargs: events.append("hide")
            token = app._dictation_session.start_capture()
            sessions.app_method("_transcribe", namespace)(app, session_token=token)
            self.assertEqual(decode.call_count, 2 if retry else 1)
            app._insert.assert_called_once_with("Keep these spoken words.")
            last_asr = max(i for i, event in enumerate(events) if event == "asr")
            self.assertEqual(events[last_asr:last_asr + 3], ["asr", "paste", "hide"])
            app._report_dictation_issue.assert_not_called()


if __name__ == "__main__":
    unittest.main()
