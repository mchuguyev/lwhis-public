import unittest

from live_decode import (
    DEFAULT_LIVE_DECODE,
    LIVE_DECODE_BEAM_2,
    LIVE_DECODE_BEAM_3,
    LIVE_DECODE_BEAM_5,
    LIVE_DECODE_GREEDY,
    active_decode_mode,
    decode_diagnostics_label,
    decode_mode_from_beam_size,
    decode_unavailable_reason,
    live_decode_options,
    normalize_live_decode,
    transcribe_decode_kwargs,
)


class LiveDecodeTests(unittest.TestCase):
    def test_normalize_unknown_decode_mode(self):
        self.assertEqual(normalize_live_decode("beam-2"), LIVE_DECODE_BEAM_2)
        self.assertEqual(normalize_live_decode("missing"), DEFAULT_LIVE_DECODE)
        self.assertEqual(normalize_live_decode(None), DEFAULT_LIVE_DECODE)

    def test_decode_mode_from_beam_size(self):
        self.assertEqual(decode_mode_from_beam_size(None), LIVE_DECODE_GREEDY)
        self.assertEqual(decode_mode_from_beam_size(2), LIVE_DECODE_BEAM_2)
        self.assertEqual(decode_mode_from_beam_size(3), LIVE_DECODE_BEAM_3)
        self.assertEqual(decode_mode_from_beam_size(5), LIVE_DECODE_BEAM_5)
        self.assertEqual(decode_mode_from_beam_size(9), LIVE_DECODE_GREEDY)

    def test_transcribe_kwargs_for_greedy_do_not_include_beam_size(self):
        self.assertEqual(transcribe_decode_kwargs(LIVE_DECODE_GREEDY), {})

    def test_transcribe_kwargs_for_beam_include_beam_size_when_available(self):
        self.assertEqual(
            transcribe_decode_kwargs(LIVE_DECODE_BEAM_2, beam_available=True),
            {"beam_size": 2},
        )

    def test_beam_falls_back_to_greedy_when_unavailable(self):
        self.assertEqual(
            active_decode_mode(LIVE_DECODE_BEAM_2, beam_available=False),
            LIVE_DECODE_GREEDY,
        )
        self.assertEqual(
            transcribe_decode_kwargs(LIVE_DECODE_BEAM_2, beam_available=False),
            {},
        )
        self.assertIn(
            "Beam Search unavailable",
            decode_unavailable_reason(LIVE_DECODE_BEAM_2, beam_available=False),
        )
        self.assertEqual(
            decode_diagnostics_label(LIVE_DECODE_BEAM_2, beam_available=False),
            "Greedy (Beam unavailable)",
        )

    def test_decode_options_annotate_unavailable_beam_modes(self):
        options = live_decode_options(beam_available=False)

        self.assertTrue(options[0]["enabled"])
        self.assertEqual(options[0]["value"], LIVE_DECODE_GREEDY)
        beam_options = [item for item in options if item["value"] == LIVE_DECODE_BEAM_2]
        self.assertEqual(len(beam_options), 1)
        self.assertFalse(beam_options[0]["enabled"])
        self.assertIn("unavailable", beam_options[0]["label"])


if __name__ == "__main__":
    unittest.main()
