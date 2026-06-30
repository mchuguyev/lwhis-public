import unittest

from dictation_language import (
    DICTATION_LANGUAGE_ENGLISH,
    DICTATION_LANGUAGE_ENGLISH_RUSSIAN,
    dictation_allowed_result_languages,
    dictation_asr_language,
    dictation_language_flag,
    dictation_language_mode_for_shift,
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


if __name__ == "__main__":
    unittest.main()
