"""Window metadata must not discard retained speech or hide real decode loops."""

import copy
import unittest
from unittest.mock import Mock, patch

import numpy as np

from lwhis_common import asr_audio_filter as filters
from dictation_debug import dictation_rejection_reason
from dictation_quality import should_run_repetition_quality_recovery
from tests.test_asr_segment_density import clean_dictation, tone
from tests import test_dictation_session as sessions


def stale_score_result():
    return {
        "text": "Please keep the complete spoken sentence. Okay. Okay.", "language": "en",
        "segments": [
            {"text": "Please keep the complete spoken sentence.", "start": 0, "end": 5,
             "seek": 0, "compression_ratio": 1.2, "no_speech_prob": 0.01},
            {"text": " Okay.", "start": 5, "end": 6,
             "seek": 500, "compression_ratio": 10.53, "no_speech_prob": 0.01},
            {"text": " Okay.", "start": 6, "end": 7,
             "seek": 500, "compression_ratio": 10.53, "no_speech_prob": 0.01},
        ],
    }


def loop_result():
    segments = [{"text": " Repeat these words.", "seek": 0, "compression_ratio": 8.0,
                 "no_speech_prob": 0.01} for _ in range(18)]
    # A valid ending prevents the existing repeated-tail cleanup from resolving
    # the middle loop on its own.
    segments.append({"text": " Finish this idea.", "seek": 0, "compression_ratio": 8.0,
                     "no_speech_prob": 0.01})
    return {"text": "".join(s["text"] for s in segments).strip(),
            "segments": segments, "language": "en"}


class CompressionWindowTests(unittest.TestCase):
    def test_retained_window_replaces_stale_score_for_both_profiles(self):
        result = stale_score_result()
        before = copy.deepcopy(result)
        for profile in ("dictation", "live"):
            self.assertTrue(filters.should_keep_result(result, audio=tone(8), profile=profile))
        self.assertEqual(result, before)
        self.assertNotEqual(dictation_rejection_reason(
            result, text=result["text"], audio=tone(8), sample_rate=16000,
            allowed_languages={"en"},
        ), "high_compression_ratio")

    def test_repetition_split_across_segments_still_rejected(self):
        result = loop_result()
        for profile in ("dictation", "live"):
            self.assertTrue(filters.has_pathological_compression(result["segments"]))
            self.assertFalse(filters.should_keep_result(result, profile=profile))
        self.assertEqual(dictation_rejection_reason(
            result, text=result["text"], audio=tone(20), sample_rate=16000,
            allowed_languages={"en"},
        ), "high_compression_ratio")

    def test_windows_are_not_merged_or_diluted_by_other_windows(self):
        short = [{"text": "Okay.", "seek": n * 100, "compression_ratio": 8}
                 for n in range(18)]
        self.assertFalse(filters.has_pathological_compression(short))
        bad = loop_result()["segments"]
        self.assertTrue(filters.has_pathological_compression(bad + [
            {"text": "This separate window must not disguise the loop.", "seek": 3000,
             "compression_ratio": 1.0},
        ]))

    def test_unknown_window_identity_keeps_conservative_gate(self):
        for seek in (None, -1, float("nan"), float("inf"), "unknown"):
            self.assertTrue(filters.has_pathological_compression([
                {"text": "Okay.", "seek": seek, "compression_ratio": 8},
            ]))

    def test_ordinary_result_does_not_run_compression_or_extra_acoustic_scan(self):
        result = stale_score_result()
        for segment in result["segments"]:
            segment["compression_ratio"] = 1.0
        with patch.object(filters.zlib, "compress", side_effect=AssertionError("extra compression")), \
             patch.object(filters, "_segment_speech_activity_status", side_effect=AssertionError("extra scan")):
            self.assertIs(filters.filter_unsupported_transcript_segments(
                result, audio=tone(8), density_only=True,
            ), result)

    def test_rechecked_score_does_not_bypass_other_guards(self):
        for change in ("language", "silence", "no_speech", "overrun"):
            result, audio = stale_score_result(), tone(8)
            if change == "language":
                result["language"] = "de"
            elif change == "silence":
                audio[:] = 0
            elif change == "no_speech":
                for segment in result["segments"]:
                    segment["no_speech_prob"] = 0.99
            else:
                result["segments"][-1]["end"] = 20
            self.assertFalse(filters.should_keep_result(result, audio=audio, allowed_languages={"en"}))

    def local_case(self):
        segments = [
            {"text": "Keep this sentence.", "start": 0, "end": 2, "seek": 0,
             "compression_ratio": 1.0, "no_speech_prob": 0.01},
            {"text": loop_result()["text"], "start": 2, "end": 22, "seek": 200,
             "compression_ratio": 8.0, "no_speech_prob": 0.01},
            {"text": "Keep this one too.", "start": 22, "end": 24, "seek": 2200,
             "compression_ratio": 1.0, "no_speech_prob": 0.01},
        ]
        return np.concatenate((tone(2), np.zeros(16000 * 20, dtype=np.float32), tone(2))), {
            "text": " ".join(s["text"] for s in segments), "segments": segments, "language": "en",
        }

    def test_silent_compressed_fragment_is_removed_locally(self):
        audio, result = self.local_case()
        before = copy.deepcopy(result)
        for profile in ("dictation", "live"):
            cleaned = filters.filter_unsupported_transcript_segments(
                result, audio=audio, profile=profile, density_only=True,
            )
            self.assertEqual(cleaned["text"], "Keep this sentence. Keep this one too.")
            self.assertEqual(cleaned["_segment_cleanup"]["compression_removed_segment_indices"], [1])
            self.assertTrue(filters.should_keep_result(cleaned, audio=audio, profile=profile))
        self.assertEqual(result, before)

    def test_uncertain_fragment_is_not_deleted(self):
        for uncertainty in ("audio", "mapping", "overlap", "collapsed", "words", "out_of_range"):
            audio, result = self.local_case()
            if uncertainty == "audio":
                audio = tone(24)
            elif uncertainty == "mapping":
                result["text"] = "Unmapped text. " + result["text"]
            elif uncertainty == "overlap":
                result["segments"][0]["end"] = 3
            elif uncertainty == "collapsed":
                result["segments"][1].update(start=10, end=10)
            elif uncertainty == "words":
                result["segments"][1]["words"] = [{"start": 10, "end": 10}]
            else:
                result["segments"][1]["end"] = 100
            self.assertIs(filters.filter_unsupported_transcript_segments(
                result, audio=audio, density_only=True,
            ), result, uncertainty)

    def test_dictation_cleanup_and_decision_keep_remaining_sentences(self):
        from dictation_quality import dictation_result_keep_decision
        audio, result = self.local_case()
        app = Mock(_prompt_glossary_terms=[])
        text, _, cleanup = clean_dictation(app, result, audio)
        self.assertEqual(text, "Keep this sentence. Keep this one too.")
        self.assertTrue(dictation_result_keep_decision(
            result, text=text, audio=audio, transcript_cleanup=cleanup,
        ).keep)


class RepetitionRecoveryTests(unittest.TestCase):
    def test_accepted_stale_score_pastes_without_retry(self):
        result = stale_score_result()
        decode = Mock(return_value=result)
        app, namespace = sessions.DictationSessionTests().long_app(decode)
        token = app._dictation_session.start_capture()
        sessions.app_method("_transcribe", namespace)(app, session_token=token)
        decode.assert_called_once()
        app._insert.assert_called_once_with(result["text"])

    def test_one_prompt_free_retry_keeps_guards_and_pastes_before_hiding(self):
        for mode in ("english", "english_russian"):
            events = []
            responses = iter([loop_result(), {"text": "Recovered spoken sentence.", "language": "en"}])

            def decode(request):
                events.append("asr")
                return next(responses)

            decode_mock = Mock(side_effect=decode)
            app, namespace = sessions.DictationSessionTests().long_app(decode_mock)
            app._insert.side_effect = lambda text: events.append("paste") or True
            app._dictation_feedback.hide_processing.side_effect = lambda **kwargs: events.append("hide")
            token = app._dictation_session.start_capture()
            sessions.app_method("_transcribe", namespace)(app, session_token=token, language_mode=mode)
            self.assertEqual(decode_mock.call_count, 2)
            first, retry = [call.args[0] for call in decode_mock.call_args_list]
            self.assertIsNone(retry.initial_prompt)
            self.assertEqual(retry.options, {**first.options, "condition_on_previous_text": False})
            self.assertEqual(retry.decode_mode, first.decode_mode)
            self.assertEqual(retry.language, first.language)
            self.assertNotEqual(retry.request_id, first.request_id)
            self.assertEqual(events[events.index("paste") - 1:events.index("paste") + 2],
                             ["asr", "paste", "hide"])
            feedback = app._dictation_feedback.show_processing.call_args.kwargs
            self.assertTrue(feedback["second_attempt"])
            self.assertFalse(feedback["animated"])
            saved = app._save_recent_dictation.call_args.kwargs["record"]
            self.assertEqual(saved["fallback_metadata"]["fallback_reason"], "repetition_quality")
            self.assertTrue(saved["fallback"]["accepted"])

    def test_rejected_retry_stops_after_two_passes(self):
        decode = Mock(return_value=loop_result())
        app, namespace = sessions.DictationSessionTests().long_app(decode)
        token = app._dictation_session.start_capture()
        sessions.app_method("_transcribe", namespace)(app, session_token=token)
        self.assertEqual(decode.call_count, 2)
        app._insert.assert_not_called()
        self.assertFalse(app._processing)
        self.assertEqual(app._processed_requests_total, 0)

    def test_cancel_during_repetition_retry_prevents_late_paste(self):
        calls = []

        def decode(request):
            calls.append(request)
            if len(calls) == 1:
                return loop_result()
            app._dictation_session.cancel(token)
            return {"text": "Do not paste a cancelled request.", "language": "en"}

        app, namespace = sessions.DictationSessionTests().long_app(decode)
        token = app._dictation_session.start_capture()
        sessions.app_method("_transcribe", namespace)(app, session_token=token)
        self.assertEqual(len(calls), 2)
        app._insert.assert_not_called()

    def test_nonrepetition_rejection_does_not_add_a_quality_retry(self):
        result = {"text": "Ordinary words.", "language": "en",
                  "segments": [{"text": "Ordinary words.", "no_speech_prob": 0.99}]}
        decode = Mock(return_value=result)
        app, namespace = sessions.DictationSessionTests().long_app(decode)
        token = app._dictation_session.start_capture()
        sessions.app_method("_transcribe", namespace)(app, session_token=token)
        decode.assert_called_once()
        app._insert.assert_not_called()

    def test_retry_requires_long_active_nonempty_quality_result(self):
        kwargs = dict(text=loop_result()["text"], transcript_cleanup={},
                      audio_duration_seconds=8, active_seconds=4)
        self.assertTrue(should_run_repetition_quality_recovery("quality", loop_result(), **kwargs))
        for changes in ({"audio_duration_seconds": 4}, {"active_seconds": 0.5}, {"text": ""},
                        {"audio_duration_seconds": float("nan")}, {"active_seconds": None}):
            self.assertFalse(should_run_repetition_quality_recovery(
                "quality", loop_result(), **{**kwargs, **changes},
            ))
        self.assertFalse(should_run_repetition_quality_recovery("short_fast", loop_result(), **kwargs))


if __name__ == "__main__":
    unittest.main()
