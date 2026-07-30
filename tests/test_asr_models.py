import unittest

import asr_models
import live_models


class ASRModelCatalogTests(unittest.TestCase):
    def test_default_model_is_large_v3(self):
        self.assertEqual(asr_models.DEFAULT_MODEL_KEY, "large-v3")
        self.assertEqual(asr_models.DEFAULT_LIVE_MODEL_KEY, "turbo")
        self.assertEqual(asr_models.DEFAULT_FINAL_MODEL_KEY, "large-v3")
        self.assertIn(asr_models.DEFAULT_MODEL_KEY, asr_models.MODELS)

    def test_live_models_is_compatibility_shim(self):
        self.assertIs(live_models.MODELS, asr_models.MODELS)
        self.assertEqual(live_models.DEFAULT_MODEL_KEY, asr_models.DEFAULT_MODEL_KEY)
        self.assertEqual(live_models.DEFAULT_LIVE_MODEL_KEY, asr_models.DEFAULT_LIVE_MODEL_KEY)
        self.assertEqual(live_models.DEFAULT_FINAL_MODEL_KEY, asr_models.DEFAULT_FINAL_MODEL_KEY)

    def test_expected_model_keys_are_available(self):
        self.assertEqual(
            set(asr_models.MODELS),
            {"turbo", "turbo-q4", "large-v3", "distil", "medium"},
        )


if __name__ == "__main__":
    unittest.main()
