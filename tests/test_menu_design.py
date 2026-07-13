import unittest

from menu_design import menu_overview_labels, summary_labels


class MenuDesignTests(unittest.TestCase):
    def test_summary_labels_show_current_choices(self):
        self.assertEqual(
            summary_labels(
                dictation_input_name="MacBook Pro Microphone",
                live_input_name="BlackHole 2ch",
                model_key="large-v3",
            ),
            [
                "🎙️ Dictation: MacBook Pro Microphone",
                "🎧 Live Source: BlackHole 2ch",
                "🧠 Model: large-v3",
            ],
        )

    def test_top_level_menu_is_action_summary_then_submenus(self):
        self.assertEqual(
            menu_overview_labels(
                live_active=False,
                dictation_input_name="MacBook Pro Microphone",
                live_input_name="BlackHole 2ch",
                model_key="large-v3",
            ),
            [
                "🆕 New Live Call",
                "🎙️ Dictation: MacBook Pro Microphone",
                "🎧 Live Source: BlackHole 2ch",
                "🧠 Model: large-v3",
                "⚙️ Dictation",
                "📋 Copy Last Dictation",
                "📝 Live Transcript",
                "🧠 Model",
                "🔐 Accessibility Permission",
                "⏻ Quit",
            ],
        )

    def test_top_level_menu_inlines_live_call_windows(self):
        labels = menu_overview_labels(
            live_active=True,
            dictation_input_name="Mic",
            live_input_name="BlackHole",
            model_key="large-v3",
            call_labels=("2026-06-18 Recording", "2026-06-18 Done"),
        )
        self.assertEqual(labels[:3], [
            "🆕 New Live Call",
            "2026-06-18 Recording",
            "2026-06-18 Done",
        ])


if __name__ == "__main__":
    unittest.main()
