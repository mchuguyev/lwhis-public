import unittest

from dictation_feedback import (
    DictationFeedback,
    HUD_STATE_LISTENING,
    HUD_STATE_PROCESSING,
    hud_frame_near_rect,
    hud_label_for_state,
    hud_label_frame,
    hud_pulse_fraction,
    hud_resolved_style_for_state,
    hud_size_for_state,
    hud_style_for_state,
)
from dictation_language import DICTATION_LANGUAGE_ENGLISH_RUSSIAN


class DictationFeedbackTests(unittest.TestCase):
    def test_hud_frame_prefers_above_caret(self):
        frame = hud_frame_near_rect(
            (100, 100, 2, 20),
            (0, 0, 800, 600),
            size=(120, 30),
            gap=8,
        )

        self.assertEqual(frame, (100.0, 128.0, 120.0, 30.0))

    def test_hud_frame_falls_below_near_top_edge(self):
        frame = hud_frame_near_rect(
            (100, 570, 2, 20),
            (0, 0, 800, 600),
            size=(120, 30),
            gap=8,
        )

        self.assertEqual(frame, (100.0, 532.0, 120.0, 30.0))

    def test_hud_frame_clamps_inside_screen_width(self):
        frame = hud_frame_near_rect(
            (790, 100, 2, 20),
            (0, 0, 800, 600),
            size=(120, 30),
            gap=8,
        )

        self.assertEqual(frame[0], 672.0)

    def test_hud_label_distinguishes_listening(self):
        self.assertEqual(hud_label_for_state(HUD_STATE_LISTENING), "🎙 Listening... 🇺🇸")

    def test_hud_label_shows_mixed_language_listening_flag(self):
        self.assertEqual(
            hud_label_for_state(
                HUD_STATE_LISTENING,
                language_mode=DICTATION_LANGUAGE_ENGLISH_RUSSIAN,
            ),
            "🎙 Listening... 🇺🇸🇷🇺",
        )

    def test_show_listening_passes_language_mode_to_state_request(self):
        feedback = DictationFeedback()
        calls = []
        feedback._request_state = lambda state, **kwargs: calls.append((state, kwargs))

        feedback.show_listening(DICTATION_LANGUAGE_ENGLISH_RUSSIAN)

        self.assertEqual(
            calls,
            [(HUD_STATE_LISTENING, {"language_mode": DICTATION_LANGUAGE_ENGLISH_RUSSIAN})],
        )

    def test_hud_label_distinguishes_transcribing(self):
        self.assertEqual(hud_label_for_state(HUD_STATE_PROCESSING), "✍️ Transcribing...")

    def test_hud_label_frame_keeps_text_vertically_centered_inside_panel(self):
        frame = hud_label_frame(width=188.0, height=30.0)

        self.assertEqual(frame, (12.0, 3.0, 164.0, 20.0))

    def test_hud_size_keeps_listening_and_processing_labels_inside_panel(self):
        listening = hud_size_for_state(HUD_STATE_LISTENING)
        processing = hud_size_for_state(HUD_STATE_PROCESSING)

        self.assertEqual(listening[1], 30.0)
        self.assertEqual(processing[1], 30.0)
        self.assertLessEqual(listening[0], 188.0)
        self.assertLessEqual(processing[0], 188.0)

    def test_hud_style_includes_base_and_pulse_colors(self):
        style = hud_style_for_state(HUD_STATE_LISTENING)

        self.assertIn("background", style)
        self.assertIn("background_pulse", style)
        self.assertIn("border", style)
        self.assertIn("border_pulse", style)
        self.assertEqual(len(style["background"]), 4)
        self.assertEqual(len(style["border_pulse"]), 4)

    def test_hud_pulse_fraction_moves_smoothly_through_cycle(self):
        fractions = [hud_pulse_fraction(step, total_steps=8) for step in range(5)]

        self.assertEqual(fractions[0], 0.0)
        self.assertLess(fractions[0], fractions[1])
        self.assertLess(fractions[1], fractions[2])
        self.assertGreater(fractions[4], fractions[3])

    def test_hud_resolved_style_has_intermediate_pulse_values(self):
        base = hud_resolved_style_for_state(HUD_STATE_LISTENING, pulse_fraction=0.0)
        middle = hud_resolved_style_for_state(HUD_STATE_LISTENING, pulse_fraction=0.5)
        pulse = hud_resolved_style_for_state(HUD_STATE_LISTENING, pulse_fraction=1.0)

        self.assertLess(base["background"][0], middle["background"][0])
        self.assertLess(middle["background"][0], pulse["background"][0])
        self.assertLess(base["border_width"], middle["border_width"])
        self.assertLess(middle["border_width"], pulse["border_width"])

    def test_hud_pulse_timer_is_cancelled_by_hide(self):
        feedback = DictationFeedback()

        feedback._start_pulse(HUD_STATE_LISTENING)
        self.assertIsNotNone(feedback._pulse_timer)

        feedback._hide_hud()
        self.assertIsNone(feedback._pulse_timer)


if __name__ == "__main__":
    unittest.main()
