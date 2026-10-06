import unittest

import numpy as np

from dictation_quality import (
    DICTATION_MODEL_KEY,
    DICTATION_MODEL_CHOICES,
    DICTATION_DECODE_MODE,
    DICTATION_SHORT_FAST_AUDIO_SECONDS,
    DICTATION_SHORT_FAST_QUALITY_FALLBACK_MIN_AUDIO_SECONDS,
    DICTATION_EMPTY_QUALITY_RECOVERY_MIN_AUDIO_SECONDS,
    DICTATION_EMPTY_QUALITY_RECOVERY_MIN_ACTIVE_SECONDS,
    DICTATION_TRANSCRIBE_PROFILE_QUALITY,
    DICTATION_TRANSCRIBE_PROFILE_SHORT_FAST,
    dictation_model_label,
    dictation_decode_mode,
    dictation_transcribe_request,
    dictation_result_keep_decision,
    dictation_decode_label,
    dictation_transcribe_profile,
    dictation_transcribe_kwargs,
    dictation_empty_quality_recovery_options,
    normalize_dictation_model_key,
    should_transcribe_dictation_audio,
    should_run_short_fast_quality_fallback,
    should_run_empty_quality_recovery,
    prepare_dictation_audio_for_asr,
    trim_dictation_audio,
)
from dictation_language import DICTATION_LANGUAGE_ENGLISH_RUSSIAN
from live_decode import LIVE_DECODE_GREEDY


class DictationQualityTests(unittest.TestCase):
    def test_silent_tail_metadata_does_not_reject_retained_speech(self):
        from asr_audio_filter import trim_trailing_unsupported_segment, trailing_transcript_segment_trim_metadata
        from tests.test_asr_segment_cleanup import supported_audio_with_silent_tail, transcript_with_bad_tail

        audio = supported_audio_with_silent_tail()
        for tail in ({"compression_ratio": 4.0}, {"end": 8.0}):
            with self.subTest(tail=tail):
                result = transcript_with_bad_tail(**tail)
                trim = trim_trailing_unsupported_segment(result, audio=audio)
                decision = dictation_result_keep_decision(
                    result, text=trim.text, audio=audio,
                    transcript_cleanup={"trailing_segment": trailing_transcript_segment_trim_metadata(trim)},
                )
                self.assertTrue(trim.trimmed)
                self.assertTrue(decision.keep)

    def test_segment_cleanup_does_not_bypass_bad_retained_metadata(self):
        from asr_audio_filter import trim_trailing_unsupported_segment, trailing_transcript_segment_trim_metadata
        from tests.test_asr_segment_cleanup import supported_audio_with_silent_tail, transcript_with_bad_tail

        audio = supported_audio_with_silent_tail()
        result = transcript_with_bad_tail()
        result["segments"][0]["compression_ratio"] = 4.0
        trim = trim_trailing_unsupported_segment(result, audio=audio)
        decision = dictation_result_keep_decision(
            result, text=trim.text, audio=audio,
            transcript_cleanup={"trailing_segment": trailing_transcript_segment_trim_metadata(trim)},
        )
        self.assertFalse(decision.keep)

    def test_dictation_uses_low_latency_turbo_model(self):
        self.assertEqual(DICTATION_MODEL_KEY, "turbo")

    def test_dictation_model_choices_include_turbo_and_full_model(self):
        self.assertEqual(DICTATION_MODEL_CHOICES, ("turbo", "large-v3"))
        self.assertEqual(dictation_model_label("turbo"), "Turbo")
        self.assertEqual(dictation_model_label("large-v3"), "Large V3")

    def test_invalid_dictation_model_key_falls_back_to_turbo(self):
        self.assertEqual(normalize_dictation_model_key("bogus"), "turbo")

    def test_short_trimmed_audio_selects_fast_profile(self):
        self.assertEqual(DICTATION_SHORT_FAST_AUDIO_SECONDS, 3.0)
        self.assertEqual(
            dictation_transcribe_profile(DICTATION_SHORT_FAST_AUDIO_SECONDS - 0.01),
            DICTATION_TRANSCRIBE_PROFILE_SHORT_FAST,
        )
        self.assertEqual(
            dictation_transcribe_profile(3.14),
            DICTATION_TRANSCRIBE_PROFILE_QUALITY,
        )
        self.assertEqual(
            dictation_transcribe_profile(DICTATION_SHORT_FAST_AUDIO_SECONDS),
            DICTATION_TRANSCRIBE_PROFILE_QUALITY,
        )
        self.assertEqual(
            dictation_transcribe_profile(None),
            DICTATION_TRANSCRIBE_PROFILE_QUALITY,
        )

    def test_dictation_uses_long_form_context_with_beam_3_when_available(self):
        kwargs = dictation_transcribe_kwargs(beam_available=True)

        self.assertEqual(kwargs["beam_size"], 3)
        self.assertEqual(kwargs["temperature"], 0.0)
        self.assertIsNone(kwargs["initial_prompt"])
        self.assertEqual(kwargs["language"], "en")
        self.assertTrue(kwargs["condition_on_previous_text"])
        self.assertTrue(kwargs["word_timestamps"])
        self.assertEqual(kwargs["hallucination_silence_threshold"], 1.0)
        self.assertEqual(dictation_decode_label(beam_available=True), "Beam 3")

    def test_short_fast_profile_uses_greedy_without_word_timestamps(self):
        kwargs = dictation_transcribe_kwargs(
            beam_available=True,
            audio_duration_seconds=2.0,
        )

        self.assertNotIn("beam_size", kwargs)
        self.assertEqual(kwargs["temperature"], 0.0)
        self.assertFalse(kwargs["condition_on_previous_text"])
        self.assertFalse(kwargs["word_timestamps"])
        self.assertNotIn("hallucination_silence_threshold", kwargs)
        self.assertEqual(
            dictation_decode_mode(DICTATION_TRANSCRIBE_PROFILE_SHORT_FAST),
            LIVE_DECODE_GREEDY,
        )
        self.assertEqual(
            dictation_decode_label(
                beam_available=True,
                audio_duration_seconds=2.0,
            ),
            "Greedy",
        )

    def test_short_fast_quality_fallback_skips_audio_below_speech_gate_minimum(self):
        self.assertEqual(DICTATION_SHORT_FAST_QUALITY_FALLBACK_MIN_AUDIO_SECONDS, 0.25)
        self.assertFalse(
            should_run_short_fast_quality_fallback(
                DICTATION_TRANSCRIBE_PROFILE_SHORT_FAST,
                DICTATION_SHORT_FAST_QUALITY_FALLBACK_MIN_AUDIO_SECONDS - 0.01,
            )
        )

    def test_short_fast_quality_fallback_includes_subsecond_speech(self):
        for duration in (0.25, 0.69, 0.768, 0.92, 0.95):
            self.assertTrue(should_run_short_fast_quality_fallback("short_fast", duration))
        for duration in (0, -1, float("inf"), float("nan"), None, "invalid"):
            self.assertFalse(should_run_short_fast_quality_fallback("short_fast", duration))

    def test_short_fast_quality_fallback_allows_longer_short_audio(self):
        self.assertTrue(
            should_run_short_fast_quality_fallback(
                DICTATION_TRANSCRIBE_PROFILE_SHORT_FAST,
                DICTATION_SHORT_FAST_QUALITY_FALLBACK_MIN_AUDIO_SECONDS,
            )
        )

    def test_short_fast_quality_fallback_is_only_for_short_fast_profile(self):
        self.assertFalse(
            should_run_short_fast_quality_fallback(
                DICTATION_TRANSCRIBE_PROFILE_QUALITY,
                2.0,
            )
        )

    def test_empty_quality_recovery_requires_long_active_audio_and_no_segments(self):
        self.assertEqual(DICTATION_EMPTY_QUALITY_RECOVERY_MIN_AUDIO_SECONDS, 5.0)
        self.assertEqual(DICTATION_EMPTY_QUALITY_RECOVERY_MIN_ACTIVE_SECONDS, 1.0)
        eligible = dict(
            audio_duration_seconds=31.7,
            active_seconds=15.75,
        )
        self.assertTrue(should_run_empty_quality_recovery(
            DICTATION_TRANSCRIBE_PROFILE_QUALITY, {"text": "", "segments": []}, **eligible,
        ))
        for profile, result, duration, active in (
            (DICTATION_TRANSCRIBE_PROFILE_SHORT_FAST, {}, 8.0, 3.0),
            (DICTATION_TRANSCRIBE_PROFILE_QUALITY, {"text": "Words"}, 8.0, 3.0),
            (DICTATION_TRANSCRIBE_PROFILE_QUALITY, {"segments": [{"text": "Words"}]}, 8.0, 3.0),
            (DICTATION_TRANSCRIBE_PROFILE_QUALITY, {}, 4.99, 3.0),
            (DICTATION_TRANSCRIBE_PROFILE_QUALITY, {}, 8.0, 0.99),
            (DICTATION_TRANSCRIBE_PROFILE_QUALITY, {}, float("nan"), 3.0),
        ):
            with self.subTest(profile=profile, result=result, duration=duration, active=active):
                self.assertFalse(should_run_empty_quality_recovery(
                    profile, result, audio_duration_seconds=duration, active_seconds=active,
                ))

    def test_empty_quality_recovery_options_preserve_primary_options(self):
        primary = {
            "temperature": 0.0,
            "condition_on_previous_text": True,
            "no_speech_threshold": 0.65,
            "word_timestamps": True,
            "hallucination_silence_threshold": 1.0,
        }
        recovery = dictation_empty_quality_recovery_options(primary)
        self.assertEqual(primary["no_speech_threshold"], 0.65)
        self.assertEqual(recovery["no_speech_threshold"], 0.9)
        self.assertEqual(recovery["temperature"], 0.0)
        self.assertFalse(recovery["condition_on_previous_text"])
        self.assertFalse(recovery["word_timestamps"])
        self.assertNotIn("hallucination_silence_threshold", recovery)

    def test_dictation_result_keep_decision_salvages_trimmed_repeated_tail(self):
        sample_rate = 16000
        t = np.arange(sample_rate * 3, dtype=np.float32) / float(sample_rate)
        audio = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32) * 0.04
        result = {
            "text": "Keep this useful dictation. Loop tail. Loop tail. Loop tail.",
            "language": "en",
            "segments": [{
                "text": "Keep this useful dictation. Loop tail. Loop tail. Loop tail.",
                "start": 0.0,
                "end": 3.0,
                "compression_ratio": 4.2,
                "no_speech_prob": 0.0,
            }],
        }

        decision = dictation_result_keep_decision(
            result,
            text="Keep this useful dictation.",
            audio=audio,
            sample_rate=sample_rate,
            allowed_languages={"en"},
            transcript_cleanup={"trimmed": True},
        )

        self.assertTrue(decision.keep)
        self.assertEqual(decision.salvage_reason, "trimmed_repeated_tail")

    def test_trimmed_tail_salvage_keeps_the_prepared_activity_estimate(self):
        rate = 16000
        audio = np.zeros(43520, dtype=np.float32)
        t = np.arange(rate, dtype=np.float32) / rate
        audio[rate:rate * 2] = np.sin(2 * np.pi * 440 * t) * 0.015
        preparation = prepare_dictation_audio_for_asr(audio, sample_rate=rate)
        result = {"text": "Okay, please make these changes. Loop tail. Loop tail. Loop tail.",
                  "language": "en", "segments": [{"text": "Loop tail.", "compression_ratio": 4.2}]}
        decision = dictation_result_keep_decision(
            result, text="Okay, please make these changes.", audio=preparation.audio,
            sample_rate=rate, allowed_languages={"en"}, transcript_cleanup={"trimmed": True},
            audio_preparation=preparation,
        )
        self.assertTrue(decision.keep)
        self.assertEqual(decision.salvage_reason, "trimmed_repeated_tail")

    def test_dictation_result_keep_decision_drops_untrimmed_bad_segments(self):
        sample_rate = 16000
        t = np.arange(sample_rate * 3, dtype=np.float32) / float(sample_rate)
        audio = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32) * 0.04
        result = {
            "text": "Keep this useful dictation.",
            "language": "en",
            "segments": [{
                "text": "Keep this useful dictation.",
                "start": 0.0,
                "end": 3.0,
                "compression_ratio": 4.2,
                "no_speech_prob": 0.0,
            }],
        }

        decision = dictation_result_keep_decision(
            result,
            text="Keep this useful dictation.",
            audio=audio,
            sample_rate=sample_rate,
            allowed_languages={"en"},
            transcript_cleanup={"trimmed": False},
        )

        self.assertFalse(decision.keep)

    def test_dictation_uses_supplied_active_glossary_prompt(self):
        kwargs = dictation_transcribe_kwargs(
            beam_available=True,
            initial_prompt="ASR glossary: Claude Code, BlackHole 2ch.",
        )

        self.assertEqual(kwargs["initial_prompt"], "ASR glossary: Claude Code, BlackHole 2ch.")

    def test_dictation_mixed_language_mode_uses_auto_asr_language(self):
        kwargs = dictation_transcribe_kwargs(
            beam_available=True,
            language_mode=DICTATION_LANGUAGE_ENGLISH_RUSSIAN,
        )

        self.assertIsNone(kwargs["language"])

    def test_dictation_language_override_forces_mixed_fallback_language(self):
        kwargs = dictation_transcribe_kwargs(
            beam_available=True,
            language_mode=DICTATION_LANGUAGE_ENGLISH_RUSSIAN,
            language_override="ru",
        )

        self.assertEqual(kwargs["language"], "ru")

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
        self.assertEqual(request.language, "en")
        self.assertEqual(request.decode_mode, DICTATION_DECODE_MODE)
        self.assertEqual(request.initial_prompt, "ASR glossary: Claude Code.")
        self.assertEqual(request.priority, ASR_PRIORITY_HIGH)
        self.assertEqual(request.options["temperature"], 0.0)
        self.assertTrue(request.options["condition_on_previous_text"])
        self.assertTrue(request.options["word_timestamps"])
        self.assertEqual(request.options["hallucination_silence_threshold"], 1.0)
        self.assertNotIn("beam_size", request.options)

    def test_dictation_builds_short_fast_asr_request(self):
        audio = object()

        request = dictation_transcribe_request(
            audio,
            model_repo="repo",
            sample_rate=16000,
            audio_duration_seconds=2.0,
        )

        self.assertEqual(request.decode_mode, LIVE_DECODE_GREEDY)
        self.assertFalse(request.options["condition_on_previous_text"])
        self.assertFalse(request.options["word_timestamps"])
        self.assertNotIn("hallucination_silence_threshold", request.options)

    def test_explicit_quality_profile_overrides_short_audio_duration(self):
        audio = object()

        request = dictation_transcribe_request(
            audio,
            model_repo="repo",
            sample_rate=16000,
            profile=DICTATION_TRANSCRIBE_PROFILE_QUALITY,
            audio_duration_seconds=2.0,
        )

        self.assertEqual(request.decode_mode, DICTATION_DECODE_MODE)
        self.assertTrue(request.options["condition_on_previous_text"])
        self.assertTrue(request.options["word_timestamps"])

    def test_dictation_builds_mixed_language_asr_request(self):
        audio = object()

        request = dictation_transcribe_request(
            audio,
            model_repo="repo",
            sample_rate=16000,
            language_mode=DICTATION_LANGUAGE_ENGLISH_RUSSIAN,
        )

        self.assertIsNone(request.language)

    def test_dictation_builds_forced_language_fallback_request(self):
        audio = object()

        request = dictation_transcribe_request(
            audio,
            model_repo="repo",
            sample_rate=16000,
            language_mode=DICTATION_LANGUAGE_ENGLISH_RUSSIAN,
            language_override="ru",
        )

        self.assertEqual(request.language, "ru")

    def test_dictation_falls_back_to_greedy_without_beam(self):
        kwargs = dictation_transcribe_kwargs(beam_available=False)

        self.assertNotIn("beam_size", kwargs)
        self.assertEqual(kwargs["temperature"], 0.0)
        self.assertEqual(dictation_decode_label(beam_available=False), "Greedy (Beam unavailable)")

    def test_dictation_audio_gate_rejects_short_noise_spike(self):
        audio = np.zeros(16000 * 4, dtype=np.float32)
        audio[-8000:] = 0.04

        self.assertFalse(should_transcribe_dictation_audio(audio, sample_rate=16000))

    def test_dictation_audio_gate_rejects_sustained_low_level_noise(self):
        audio = np.ones(16000 * 4, dtype=np.float32) * 0.0065

        self.assertFalse(should_transcribe_dictation_audio(audio, sample_rate=16000))

    def test_dictation_audio_gate_keeps_sustained_short_speech(self):
        audio = np.zeros(16000 * 4, dtype=np.float32)
        t = np.arange(16000, dtype=np.float32) / 16000.0
        audio[-16000:] = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32) * 0.04

        self.assertTrue(should_transcribe_dictation_audio(audio, sample_rate=16000))

    def test_dictation_trim_allows_long_hold_with_single_utterance(self):
        sample_rate = 16000
        audio = np.zeros(sample_rate * 12, dtype=np.float32)
        start = sample_rate * 6
        stop = sample_rate * 7
        t = np.arange(stop - start, dtype=np.float32) / float(sample_rate)
        audio[start:stop] = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32) * 0.04

        self.assertFalse(should_transcribe_dictation_audio(audio, sample_rate=sample_rate))

        trimmed = trim_dictation_audio(audio, sample_rate=sample_rate)

        self.assertTrue(trimmed.trimmed)
        self.assertTrue(
            should_transcribe_dictation_audio(trimmed.audio, sample_rate=sample_rate)
        )

    def test_prepare_dictation_audio_for_asr_trims_before_speech_decision(self):
        sample_rate = 16000
        audio = np.zeros(sample_rate * 12, dtype=np.float32)
        start = sample_rate * 6
        stop = sample_rate * 7
        t = np.arange(stop - start, dtype=np.float32) / float(sample_rate)
        audio[start:stop] = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32) * 0.04

        preparation = prepare_dictation_audio_for_asr(audio, sample_rate=sample_rate)

        self.assertTrue(preparation.should_transcribe)
        self.assertTrue(preparation.trimmed)
        self.assertLess(len(preparation.audio), len(audio))
        self.assertGreaterEqual(preparation.active_seconds, 1.0)
        self.assertGreater(preparation.speech_activity_ratio, 0.4)

    def test_dictation_audio_gate_rejects_low_frequency_non_speech_noise(self):
        t = np.arange(16000 * 4, dtype=np.float32) / 16000.0
        audio = np.sin(2.0 * np.pi * 80.0 * t).astype(np.float32) * 0.05

        self.assertFalse(should_transcribe_dictation_audio(audio, sample_rate=16000))


if __name__ == "__main__":
    unittest.main()
