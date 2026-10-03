import unittest
from unittest.mock import Mock

import numpy as np

from lwhis_common.whisper_alignment import alignment_forward


class WhisperAlignmentTests(unittest.TestCase):
    def test_reuses_unbatched_features_without_encoding_or_kv_cache(self):
        model = Mock()
        logits, attention = object(), object()
        model.decoder.return_value = logits, object(), attention
        features = np.arange(24, dtype=np.float16).reshape(6, 4)
        tokens = np.array([1, 2, 3])

        actual = alignment_forward(model, None, tokens, audio_features=features)

        self.assertIs(actual[0], logits)
        self.assertIs(actual[1], attention)
        model.forward_with_cross_qk.assert_not_called()
        model.encoder.assert_not_called()
        args, kwargs = model.decoder.call_args
        self.assertEqual(kwargs, {})
        np.testing.assert_array_equal(args[0], tokens[None, :])
        np.testing.assert_array_equal(args[1], features[None, :])
        self.assertEqual(args[1].dtype, features.dtype)
        self.assertTrue(np.shares_memory(args[1], features))

    def test_missing_features_preserves_original_forward(self):
        model = Mock()
        expected = object()
        model.forward_with_cross_qk.return_value = expected
        mel, tokens = np.zeros((12, 4)), np.array([1, 2])

        self.assertIs(alignment_forward(model, mel, tokens), expected)

        model.decoder.assert_not_called()
        args, kwargs = model.forward_with_cross_qk.call_args
        np.testing.assert_array_equal(args[0], mel[None, :])
        np.testing.assert_array_equal(args[1], tokens[None, :])
        self.assertEqual(kwargs, {})

    def test_each_window_and_model_uses_only_its_explicit_features(self):
        for model in (Mock(), Mock()):
            model.decoder.return_value = None, None, None
            for value in (1, 2):
                features = np.full((6, 4), value)
                alignment_forward(model, None, np.array([1]), audio_features=features)
                np.testing.assert_array_equal(model.decoder.call_args.args[1], features[None, :])
            alignment_forward(model, np.zeros((12, 4)), np.array([1]))
            model.forward_with_cross_qk.assert_called_once()
