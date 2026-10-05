import unittest
from unittest.mock import patch

import numpy as np

from lwhis_common.asr_audio_filter import (
    ASR_AUDIO_PROFILE_DICTATION,
    ASR_AUDIO_PROFILE_LIVE,
    asr_audio_preparation_metadata,
    asr_audio_trim_metadata,
    has_sufficient_speech_activity,
    is_standalone_subtitle_artifact,
    prepare_audio_for_asr,
    should_keep_result,
    speech_activity_seconds,
    trim_trailing_unsupported_segment,
    trim_repeated_transcript_tail,
    trim_to_speech_activity,
)
import lwhis_common.asr_audio_filter as shared_filter


def speech_band_audio(active_seconds, *, total_seconds=4.0, sample_rate=16000):
    audio = np.zeros(int(sample_rate * total_seconds), dtype=np.float32)
    active_samples = min(audio.size, int(round(sample_rate * active_seconds)))
    if active_samples <= 0:
        return audio
    t = np.arange(active_samples, dtype=np.float32) / float(sample_rate)
    audio[:active_samples] = (
        np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32) * 0.04
    )
    return audio


class ASRAudioFilterTests(unittest.TestCase):
    def test_prepared_activity_survives_trimmed_frame_grid_shift(self):
        for profile in (ASR_AUDIO_PROFILE_DICTATION, ASR_AUDIO_PROFILE_LIVE):
            for leading_seconds in (0.5, 1.0, 1.5):
                with self.subTest(profile=profile, leading_seconds=leading_seconds):
                    rate = 16000
                    audio = np.zeros(int(rate * (leading_seconds + 1.72)), dtype=np.float32)
                    start = int(rate * leading_seconds)
                    t = np.arange(rate, dtype=np.float32) / rate
                    audio[start:start + rate] = np.sin(2 * np.pi * 440 * t) * 0.015
                    preparation = prepare_audio_for_asr(audio, sample_rate=rate, profile=profile)
                    result = {"text": "Okay, please make these changes."}
                    self.assertEqual(preparation.active_seconds, 1.0)
                    self.assertEqual(speech_activity_seconds(preparation.audio, profile=profile)[0], 0.75)
                    self.assertFalse(should_keep_result(result, audio=preparation.audio, profile=profile))
                    self.assertTrue(should_keep_result(result, audio=preparation.audio, profile=profile,
                                                      audio_preparation=preparation))

    def test_prepared_result_does_not_rescan_speech_activity(self):
        preparation = prepare_audio_for_asr(speech_band_audio(1.0))
        with patch.object(shared_filter, "speech_activity_seconds", side_effect=AssertionError("second activity pass")):
            self.assertTrue(should_keep_result({"text": "Keep these words."}, audio=preparation.audio,
                                              audio_preparation=preparation))

    def test_prepared_activity_is_not_reused_for_another_audio_array(self):
        preparation = prepare_audio_for_asr(speech_band_audio(1.0))
        self.assertFalse(should_keep_result({"text": "Keep these words."},
                                           audio=np.zeros_like(preparation.audio),
                                           audio_preparation=preparation))

    def test_prepared_activity_keeps_silence_and_noise_rejected(self):
        rate = 16000
        t = np.arange(rate * 3, dtype=np.float32) / rate
        for audio in (np.zeros(rate * 3, dtype=np.float32), np.sin(2 * np.pi * 80 * t) * 0.05):
            with self.subTest(peak=float(np.max(np.abs(audio)))):
                preparation = prepare_audio_for_asr(audio)
                self.assertFalse(preparation.should_transcribe)
                self.assertFalse(should_keep_result({"text": "Okay."}, audio=preparation.audio,
                                                   audio_preparation=preparation))

    def test_prepared_activity_preserves_density_and_asr_metadata_guards(self):
        preparation = prepare_audio_for_asr(speech_band_audio(1.0))
        for result in (
            {"text": "One two three four five six seven."},
            {"text": "Okay.", "language": "de"},
            {"text": "Okay.", "segments": [{"text": "Okay.", "no_speech_prob": 0.95}]},
            {"text": "Okay.", "segments": [{"text": "Okay.", "compression_ratio": 4.0}]},
            {"text": "Okay.", "segments": [{"text": "Okay.", "end": 10.0}]},
        ):
            with self.subTest(result=result):
                self.assertFalse(should_keep_result(result, audio=preparation.audio, allowed_languages={"en"},
                                                   audio_preparation=preparation))

    def test_live_profile_rejects_sparse_tail_activity(self):
        audio = np.zeros(16000 * 4, dtype=np.float32)
        t = np.arange(16000, dtype=np.float32) / 16000.0
        audio[-16000:] = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32) * 0.04

        self.assertFalse(
            has_sufficient_speech_activity(
                audio,
                sample_rate=16000,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )
        )

    def test_dictation_profile_keeps_short_speech_band_utterance(self):
        audio = np.zeros(16000 * 4, dtype=np.float32)
        t = np.arange(16000, dtype=np.float32) / 16000.0
        audio[-16000:] = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32) * 0.04

        self.assertTrue(
            has_sufficient_speech_activity(
                audio,
                sample_rate=16000,
                profile=ASR_AUDIO_PROFILE_DICTATION,
            )
        )

    def test_profiles_reject_low_frequency_non_speech_noise(self):
        t = np.arange(16000 * 4, dtype=np.float32) / 16000.0
        audio = np.sin(2.0 * np.pi * 80.0 * t).astype(np.float32) * 0.05

        self.assertFalse(
            has_sufficient_speech_activity(
                audio,
                sample_rate=16000,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )
        )
        self.assertFalse(
            has_sufficient_speech_activity(
                audio,
                sample_rate=16000,
                profile=ASR_AUDIO_PROFILE_DICTATION,
            )
        )

    def test_speech_activity_seconds_uses_speech_band(self):
        t = np.arange(16000 * 4, dtype=np.float32) / 16000.0
        audio = np.sin(2.0 * np.pi * 80.0 * t).astype(np.float32) * 0.05

        active, total = speech_activity_seconds(
            audio,
            sample_rate=16000,
            profile=ASR_AUDIO_PROFILE_LIVE,
        )

        self.assertEqual(total, 4.0)
        self.assertEqual(active, 0.0)

    def test_trim_to_speech_activity_removes_outer_silence(self):
        sample_rate = 16000
        audio = np.zeros(sample_rate * 5, dtype=np.float32)
        start = sample_rate * 2
        stop = sample_rate * 3
        t = np.arange(stop - start, dtype=np.float32) / float(sample_rate)
        audio[start:stop] = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32) * 0.04

        result = trim_to_speech_activity(
            audio,
            sample_rate=sample_rate,
            profile=ASR_AUDIO_PROFILE_DICTATION,
        )
        metadata = asr_audio_trim_metadata(result, sample_rate=sample_rate)

        self.assertTrue(result.trimmed)
        self.assertLess(len(result.audio), len(audio))
        self.assertGreaterEqual(metadata["start_seconds"], 1.25)
        self.assertLessEqual(metadata["start_seconds"], 2.0)
        self.assertGreaterEqual(metadata["end_seconds"], 3.0)
        self.assertLessEqual(metadata["end_seconds"], 3.9)

    def test_trim_to_speech_activity_keeps_audio_without_activity(self):
        sample_rate = 16000
        t = np.arange(sample_rate * 4, dtype=np.float32) / float(sample_rate)
        audio = np.sin(2.0 * np.pi * 80.0 * t).astype(np.float32) * 0.05

        result = trim_to_speech_activity(
            audio,
            sample_rate=sample_rate,
            profile=ASR_AUDIO_PROFILE_DICTATION,
        )
        metadata = asr_audio_trim_metadata(result, sample_rate=sample_rate)

        self.assertFalse(result.trimmed)
        self.assertEqual(len(result.audio), len(audio))
        self.assertIsNone(metadata["active_start_seconds"])

    def test_prepare_audio_for_asr_trims_before_speech_decision(self):
        sample_rate = 16000
        audio = np.zeros(sample_rate * 12, dtype=np.float32)
        start = sample_rate * 6
        stop = sample_rate * 7
        t = np.arange(stop - start, dtype=np.float32) / float(sample_rate)
        audio[start:stop] = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32) * 0.04

        result = prepare_audio_for_asr(
            audio,
            sample_rate=sample_rate,
            profile=ASR_AUDIO_PROFILE_LIVE,
        )
        metadata = asr_audio_preparation_metadata(result, sample_rate=sample_rate)

        self.assertTrue(result.should_transcribe)
        self.assertTrue(metadata["trimmed"])
        self.assertLess(metadata["duration_seconds"], 12.0)
        self.assertGreaterEqual(metadata["speech_activity_seconds"], 1.0)

    def test_prepare_audio_for_asr_uses_single_speech_activity_pass(self):
        calls = []
        original = shared_filter._speech_activity_frame_ranges

        def wrapped(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        audio = speech_band_audio(2.0, total_seconds=4.0)
        with patch.object(shared_filter, "_speech_activity_frame_ranges", wrapped):
            result = prepare_audio_for_asr(
                audio,
                sample_rate=16000,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )

        self.assertTrue(result.should_transcribe)
        self.assertEqual(len(calls), 1)

    def test_prepare_audio_for_asr_rejects_silence(self):
        result = prepare_audio_for_asr(
            np.zeros(16000 * 3, dtype=np.float32),
            sample_rate=16000,
            profile=ASR_AUDIO_PROFILE_LIVE,
        )

        self.assertFalse(result.should_transcribe)
        self.assertEqual(result.reason, "silent audio")

    def test_text_alone_does_not_establish_a_subtitle_artifact(self):
        self.assertFalse(is_standalone_subtitle_artifact("Subtitles by the Amara.org community"))
        self.assertFalse(is_standalone_subtitle_artifact("Thank you for watching, and see you in the next video!"))
        self.assertFalse(is_standalone_subtitle_artifact("To be continued..."))

    def test_keeps_normal_sentences_with_artifact_words(self):
        self.assertFalse(is_standalone_subtitle_artifact("We need subtitles by Friday for the demo."))
        self.assertFalse(is_standalone_subtitle_artifact("He said thank you for watching and then moved on."))
        self.assertTrue(should_keep_result({"text": "We need subtitles by Friday for the demo."}))
        self.assertTrue(should_keep_result({"text": "Subtitles by the Amara.org community"}))

    def test_trim_trailing_unsupported_segment_removes_silent_tail(self):
        audio = speech_band_audio(3.0, total_seconds=4.0)
        result = {
            "text": "Keep this useful note. Phantom generated words.",
            "segments": [
                {
                    "start": 0.0,
                    "end": 3.0,
                    "text": "Keep this useful note.",
                },
                {
                    "start": 3.8,
                    "end": 4.0,
                    "text": " Phantom generated words.",
                },
            ],
        }

        trim = trim_trailing_unsupported_segment(
            result,
            audio=audio,
            profile=ASR_AUDIO_PROFILE_DICTATION,
        )

        self.assertTrue(trim.trimmed)
        self.assertEqual(trim.text, "Keep this useful note.")

    def test_trim_trailing_unsupported_segment_removes_glossary_like_silent_tail(self):
        audio = speech_band_audio(3.0, total_seconds=4.0)
        result = {
            "text": "Keep this useful note. GlossaryTerm ProductName.",
            "segments": [
                {
                    "start": 0.0,
                    "end": 3.0,
                    "text": "Keep this useful note.",
                },
                {
                    "start": 3.8,
                    "end": 4.0,
                    "text": " GlossaryTerm ProductName.",
                },
            ],
        }

        trim = trim_trailing_unsupported_segment(
            result,
            audio=audio,
            profile=ASR_AUDIO_PROFILE_DICTATION,
        )

        self.assertTrue(trim.trimmed)
        self.assertEqual(trim.text, "Keep this useful note.")

    def test_trim_trailing_unsupported_segment_keeps_audio_supported_tail(self):
        audio = speech_band_audio(4.0, total_seconds=4.0)
        result = {
            "text": "Keep this useful note. Real final words.",
            "segments": [
                {
                    "start": 0.0,
                    "end": 3.0,
                    "text": "Keep this useful note.",
                },
                {
                    "start": 3.0,
                    "end": 4.0,
                    "text": " Real final words.",
                },
            ],
        }

        trim = trim_trailing_unsupported_segment(
            result,
            audio=audio,
            profile=ASR_AUDIO_PROFILE_DICTATION,
        )

        self.assertFalse(trim.trimmed)
        self.assertEqual(trim.text, result["text"])

    def test_trim_trailing_unsupported_segment_keeps_tail_without_audio_evidence(self):
        result = {
            "text": "Keep this useful note. Real final words.",
            "segments": [
                {
                    "start": 0.0,
                    "end": 3.0,
                    "text": "Keep this useful note.",
                },
                {
                    "start": 3.0,
                    "end": 5.0,
                    "text": " Real final words.",
                },
            ],
        }

        trim = trim_trailing_unsupported_segment(
            result,
            profile=ASR_AUDIO_PROFILE_DICTATION,
        )

        self.assertFalse(trim.trimmed)
        self.assertEqual(trim.text, result["text"])

    def test_should_keep_result_reuses_profiled_sparse_audio_check(self):
        audio = np.zeros(16000 * 8, dtype=np.float32)
        audio[:800] = 0.08

        self.assertFalse(
            should_keep_result(
                {
                    "text": (
                        "In this video, I will show you how to install "
                        "GCP on your Android device."
                    )
                },
                audio=audio,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )
        )

    def test_should_reject_subtitle_style_hallucination_on_sparse_audio(self):
        audio = np.zeros(16000 * 8, dtype=np.float32)
        audio[:800] = 0.08

        self.assertFalse(
            should_keep_result(
                {
                    "text": (
                        "Thank you for watching, and see you in the next video!"
                    )
                },
                audio=audio,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )
        )

    def test_should_reject_segment_that_runs_far_beyond_chunk_audio(self):
        audio = speech_band_audio(3.0, total_seconds=3.0)

        self.assertFalse(
            should_keep_result(
                {
                    "text": "www.patreon.com Thank you.",
                    "segments": [{
                        "start": 0.0,
                        "end": 29.98,
                        "text": "www.patreon.com Thank you.",
                        "no_speech_prob": 0.0,
                    }],
                },
                audio=audio,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )
        )

    def test_should_reject_high_compression_loop_even_with_active_audio(self):
        audio = speech_band_audio(3.0, total_seconds=3.0)

        self.assertFalse(
            should_keep_result(
                {
                    "text": "Alpha, BetaTool, GammaTerm, BetaTool, GammaTerm, BetaTool, GammaTerm.",
                    "segments": [{
                        "start": 0.0,
                        "end": 3.0,
                        "text": "Alpha, BetaTool, GammaTerm, BetaTool, GammaTerm, BetaTool, GammaTerm.",
                        "compression_ratio": 4.35,
                        "no_speech_prob": 0.0,
                    }],
                },
                audio=audio,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )
        )

    def test_should_keep_short_repetition_for_downstream_dedupe(self):
        audio = speech_band_audio(1.0, total_seconds=1.0)

        self.assertTrue(
            should_keep_result(
                {"text": "Thank you. Thank you. Thank you."},
                audio=audio,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )
        )

    def test_trim_repeated_transcript_tail_removes_sentence_loop(self):
        result = trim_repeated_transcript_tail(
            "Keep this sentence. To be continued... To be continued... To be continued..."
        )

        self.assertTrue(result.trimmed)
        self.assertEqual(result.text, "Keep this sentence.")
        self.assertEqual(result.repeat_count, 3)

    def test_trim_repeated_transcript_tail_keeps_short_repetition(self):
        result = trim_repeated_transcript_tail("No. No. No.")

        self.assertFalse(result.trimmed)
        self.assertEqual(result.text, "No. No. No.")

    def test_should_reject_nine_word_transcript_without_enough_speech_activity(self):
        audio = speech_band_audio(0.25, total_seconds=8.0)

        self.assertFalse(
            should_keep_result(
                {
                    "text": "Thank you, see you in the next video soon.",
                },
                audio=audio,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )
        )

    def test_should_keep_same_words_when_speech_activity_supports_them(self):
        audio = speech_band_audio(3.0, total_seconds=8.0)

        self.assertTrue(
            should_keep_result(
                {
                    "text": "Thank you, see you in the next video soon.",
                },
                audio=audio,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )
        )

    def test_should_reject_text_when_there_is_no_speech_activity(self):
        audio = speech_band_audio(0.0, total_seconds=2.0)

        self.assertFalse(
            should_keep_result(
                {"text": "Hello."},
                audio=audio,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )
        )

    def test_should_keep_one_word_when_quarter_second_speech_supports_it(self):
        audio = speech_band_audio(0.25, total_seconds=1.0)

        self.assertTrue(
            should_keep_result(
                {"text": "Hello."},
                audio=audio,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )
        )

    def test_should_keep_two_words_when_half_second_speech_supports_them(self):
        audio = speech_band_audio(0.5, total_seconds=1.0)

        self.assertTrue(
            should_keep_result(
                {"text": "Thank you."},
                audio=audio,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )
        )

    def test_should_keep_four_words_with_one_second_speech_activity(self):
        audio = speech_band_audio(1.0, total_seconds=2.0)

        self.assertTrue(
            should_keep_result(
                {"text": "One two three four."},
                audio=audio,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )
        )

    def test_should_reject_seven_words_with_one_second_speech_activity(self):
        audio = speech_band_audio(1.0, total_seconds=2.0)

        self.assertFalse(
            should_keep_result(
                {"text": "One two three four five six seven."},
                audio=audio,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )
        )

    def test_should_keep_dense_live_chunk_when_overall_audio_supports_it(self):
        audio = speech_band_audio(2.5, total_seconds=4.0)

        self.assertTrue(
            should_keep_result(
                {"text": "One two three four five six seven eight nine ten eleven twelve."},
                audio=audio,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )
        )

    def test_should_reject_text_too_dense_for_total_chunk_duration(self):
        audio = speech_band_audio(4.0, total_seconds=4.0)

        self.assertFalse(
            should_keep_result(
                {
                    "text": (
                        "one two three four five six seven eight nine ten eleven twelve "
                        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen "
                        "twenty twenty one twenty two twenty three twenty four twenty five"
                    )
                },
                audio=audio,
                profile=ASR_AUDIO_PROFILE_LIVE,
            )
        )


if __name__ == "__main__":
    unittest.main()
