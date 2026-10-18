import unittest

from asr_prompt import (
    apply_glossary_corrections,
    build_initial_prompt,
    normalize_glossary,
)


class ASRPromptTests(unittest.TestCase):
    def test_normalize_glossary(self):
        self.assertEqual(
            normalize_glossary("Anthropic, Fable\nRNA guide, Anthropic"),
            ["Anthropic", "Fable", "RNA guide"],
        )

    def test_build_initial_prompt(self):
        self.assertEqual(
            build_initial_prompt(["Anthropic", "RNA guide"]),
            "Use these domain terms when appropriate: Anthropic, RNA guide.",
        )

    def test_build_initial_prompt_terms_style(self):
        self.assertEqual(
            build_initial_prompt(["AWS", "GCP"], prompt_style="terms"),
            "AWS, GCP",
        )

    def test_build_initial_prompt_sentence_terms_separates_each_term(self):
        self.assertEqual(
            build_initial_prompt(["AWS", "GCP", "ACME", "FP&A"], prompt_style="sentence_terms"),
            "AWS. GCP. ACME. FP&A.",
        )

    def test_sentence_terms_preserves_internal_periods_and_phrases(self):
        self.assertEqual(
            build_initial_prompt(["U.S.A.", ".NET", "Python 3.12", "RNA guide"], prompt_style="sentence_terms"),
            "U.S.A. .NET. Python 3.12. RNA guide.",
        )

    def test_sentence_terms_does_not_make_a_prompt_without_terms(self):
        self.assertIsNone(build_initial_prompt([], prompt_style="sentence_terms"))
        self.assertIsNone(build_initial_prompt(["", "   "], prompt_style="sentence_terms"))

    def test_apply_glossary_corrections_fixes_case_and_spacing(self):
        result = apply_glossary_corrections(
            "Open ray cast and l whis.",
            ["Raycast", "LWhis"],
        )

        self.assertEqual(result.text, "Open Raycast and LWhis.")
        self.assertEqual(
            [(item.source, item.replacement) for item in result.corrections],
            [("ray cast", "Raycast"), ("l whis", "LWhis")],
        )

    def test_apply_glossary_corrections_fixes_compact_terms_with_digits(self):
        result = apply_glossary_corrections(
            "Use black hole 2 ch for capture.",
            ["BlackHole 2ch"],
        )

        self.assertEqual(result.text, "Use BlackHole 2ch for capture.")

    def test_apply_glossary_corrections_uses_conservative_near_match(self):
        result = apply_glossary_corrections(
            "Open Claude Cod now.",
            ["Claude Code"],
        )

        self.assertEqual(result.text, "Open Claude Code now.")
        self.assertTrue(result.corrections[0].reason.startswith("near_match:"))

    def test_apply_glossary_corrections_avoids_unrelated_words(self):
        result = apply_glossary_corrections(
            "release notes are ready",
            ["LWhis"],
        )

        self.assertEqual(result.text, "release notes are ready")
        self.assertEqual(result.corrections, ())


if __name__ == "__main__":
    unittest.main()
