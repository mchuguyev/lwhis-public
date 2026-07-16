import unittest

from dictation_language import (
    DICTATION_LANGUAGE_ENGLISH,
    DICTATION_LANGUAGE_ENGLISH_RUSSIAN,
    dictation_allowed_result_languages,
    dictation_asr_language,
    dictation_fallback_asr_language,
    dictation_language_flag,
    dictation_language_mode_for_shift,
    dictation_result_language,
)


class DictationLanguageTests(unittest.TestCase):
    def test_default_mode_uses_english_asr_language(self):
        self.assertEqual(
            dictation_language_mode_for_shift(False),
            DICTATION_LANGUAGE_ENGLISH,
        )
        self.assertEqual(dictation_asr_language(DICTATION_LANGUAGE_ENGLISH), "en")
        self.assertEqual(dictation_allowed_result_languages(DICTATION_LANGUAGE_ENGLISH), {"en"})
        self.assertEqual(dictation_language_flag(DICTATION_LANGUAGE_ENGLISH), "🇺🇸")

    def test_shift_mode_uses_auto_language_for_english_russian_mix(self):
        self.assertEqual(
            dictation_language_mode_for_shift(True),
            DICTATION_LANGUAGE_ENGLISH_RUSSIAN,
        )
        self.assertIsNone(dictation_asr_language(DICTATION_LANGUAGE_ENGLISH_RUSSIAN))
        self.assertEqual(
            dictation_allowed_result_languages(DICTATION_LANGUAGE_ENGLISH_RUSSIAN),
            {"en", "ru"},
        )
        self.assertEqual(dictation_language_flag(DICTATION_LANGUAGE_ENGLISH_RUSSIAN), "🇺🇸🇷🇺")

    def test_unknown_mode_falls_back_to_english(self):
        self.assertEqual(dictation_asr_language("unknown"), "en")
        self.assertEqual(dictation_allowed_result_languages("unknown"), {"en"})
        self.assertEqual(dictation_language_flag("unknown"), "🇺🇸")

    def test_result_language_normalizes_backend_names(self):
        self.assertEqual(dictation_result_language({"language": "English"}), "en")
        self.assertEqual(dictation_result_language({"language": "Russian"}), "ru")
        self.assertEqual(dictation_result_language({"language": "Ukrainian"}), "uk")
        self.assertEqual(dictation_result_language({"language": "pt-BR"}), "pt")

    def test_mixed_mode_fallbacks_ukrainian_like_result_to_russian(self):
        result = {"language": "uk", "text": "..."}

        self.assertEqual(
            dictation_fallback_asr_language(
                DICTATION_LANGUAGE_ENGLISH_RUSSIAN,
                result,
            ),
            "ru",
        )

    def test_mixed_mode_fallbacks_latin_disallowed_result_to_english(self):
        result = {"language": "es", "text": "hola test"}

        self.assertEqual(
            dictation_fallback_asr_language(
                DICTATION_LANGUAGE_ENGLISH_RUSSIAN,
                result,
            ),
            "en",
        )

    def test_mixed_mode_does_not_fallback_allowed_or_empty_results(self):
        self.assertIsNone(
            dictation_fallback_asr_language(
                DICTATION_LANGUAGE_ENGLISH_RUSSIAN,
                {"language": "ru", "text": "privet"},
            )
        )
        self.assertIsNone(
            dictation_fallback_asr_language(
                DICTATION_LANGUAGE_ENGLISH_RUSSIAN,
                {"language": "uk", "text": ""},
            )
        )
        self.assertIsNone(
            dictation_fallback_asr_language(
                DICTATION_LANGUAGE_ENGLISH,
                {"language": "uk", "text": "..."},
            )
        )


if __name__ == "__main__":
    unittest.main()
