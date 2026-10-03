"""Exercise the vendored hooks without downloading models or private fixtures."""

from dataclasses import replace
import importlib
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mlx.core as mx
import numpy as np

from vendor.mlx_whisper_beam import timing
from vendor.mlx_whisper_beam.decoding import DecodingResult
from vendor.mlx_whisper_beam.whisper import AudioEncoder, ModelDimensions, Whisper


transcription = importlib.import_module("vendor.mlx_whisper_beam.transcribe")


class WhisperAlignmentIntegrationTests(unittest.TestCase):
    def _transcribe(self, results, *, frames=6000, word_timestamps=True, **options):
        model = SimpleNamespace(
            dims=SimpleNamespace(n_mels=4, n_audio_ctx=1500),
            is_multilingual=False, num_languages=1,
            decode=Mock(side_effect=results),
        )
        tokenizer = SimpleNamespace(eot=10, timestamp_begin=20,
                                    decode=lambda tokens: " hello" * list(tokens).count(1))
        with patch.object(transcription.ModelHolder, "get_model", return_value=model), \
                patch.object(transcription, "get_tokenizer", return_value=tokenizer), \
                patch.object(transcription, "log_mel_spectrogram", return_value=mx.zeros((frames + 3000, 4))), \
                patch.object(timing, "find_alignment", return_value=[]) as alignment:
            result = transcription.transcribe(
                np.zeros(1), language="en", temperature=(0.0, 0.2),
                word_timestamps=word_timestamps, **options,
            )
        return model, alignment, result

    def _result(self, value, **changes):
        result = DecodingResult(
            audio_features=mx.full((1500, 4), value), language="en",
            tokens=[20, 1, 1520], text=" hello", temperature=0.0,
            avg_logprob=-0.1, no_speech_prob=0.01, compression_ratio=1.0,
        )
        return replace(result, **changes)

    def test_each_window_forwards_its_own_features_through_timestamp_helpers(self):
        results = [self._result(1), self._result(2)]
        model, alignment, output = self._transcribe(results)
        self.assertEqual(model.decode.call_count, 2)
        self.assertEqual(alignment.call_count, 2)
        for call, result in zip(alignment.call_args_list, results):
            self.assertIs(call.kwargs["audio_features"], result.audio_features)
        self.assertEqual(output["text"], " hello hello")

    def test_temperature_fallback_forwards_accepted_result_not_rejected_attempt(self):
        rejected = self._result(1, compression_ratio=4.0)
        accepted = self._result(2, temperature=0.2)
        model, alignment, _ = self._transcribe([rejected, accepted], frames=3000, beam_size=3)
        self.assertEqual(model.decode.call_count, 2)
        self.assertEqual(model.decode.call_args_list[0].args[1].beam_size, 3)
        self.assertIsNone(model.decode.call_args_list[1].args[1].beam_size)
        self.assertIs(alignment.call_args.kwargs["audio_features"], accepted.audio_features)

    def test_requests_without_word_timestamps_do_not_run_alignment(self):
        model, alignment, result = self._transcribe(
            [self._result(1)], frames=3000, word_timestamps=False,
        )
        model.decode.assert_called_once()
        alignment.assert_not_called()
        self.assertNotIn("words", result["segments"][0])

    def test_skipped_silence_does_not_reuse_features_in_next_window(self):
        silent = self._result(1, no_speech_prob=0.99, avg_logprob=-2.0)
        speech = self._result(2)
        _, alignment, _ = self._transcribe([silent, speech])
        alignment.assert_called_once()
        self.assertIs(alignment.call_args.kwargs["audio_features"], speech.audio_features)

    def test_empty_text_does_not_run_alignment_forward(self):
        with patch.object(timing, "alignment_forward") as forward:
            self.assertEqual(timing.find_alignment(None, None, [], None, 0), [])
        forward.assert_not_called()

    def test_real_alignment_preserves_word_times_and_probabilities_without_encoder(self):
        dims = ModelDimensions(
            n_mels=4, n_audio_ctx=8, n_audio_state=8, n_audio_head=2, n_audio_layer=1,
            n_vocab=16, n_text_ctx=16, n_text_state=8, n_text_head=2, n_text_layer=1,
        )
        tokenizer = SimpleNamespace(
            sot_sequence=[11], no_timestamps=12, eot=10,
            split_to_word_tokens=lambda tokens: ([" hello", " world", "<eot>"], [[1], [2], [10]]),
        )
        for dtype in (mx.float16, mx.float32):
            with self.subTest(dtype=dtype):
                mx.random.seed(0)
                model = Whisper(dims, dtype=dtype)
                mel = mx.random.normal((16, 4)).astype(dtype)
                features = model.encoder(mel[None, :])[0]
                mx.eval(features)
                expected = timing.find_alignment(model, tokenizer, [1, 2], mel, 16, medfilt_width=3)
                self.assertEqual(len(expected), 2)
                self.assertTrue(all(np.isfinite(word.probability) for word in expected))
                with patch.object(AudioEncoder, "__call__", side_effect=AssertionError("Encoded twice")):
                    actual = timing.find_alignment(
                        model, tokenizer, [1, 2], mel, 16, medfilt_width=3, audio_features=features,
                    )
                self.assertEqual(actual, expected)
