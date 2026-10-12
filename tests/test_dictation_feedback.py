import unittest
from unittest.mock import Mock, patch

from dictation_feedback import (
    DictationFeedback,
    HUD_TRAILING_PADDING,
    HUD_STATE_LISTENING,
    HUD_STATE_LOADING,
    HUD_STATE_PROCESSING,
    HUD_STATE_QUEUING,
    HUD_STATE_SECOND_ATTEMPT,
    HUD_STATE_RESTARTING,
    HUD_STATE_ERROR,
    HUD_STATE_NO_SPEECH,
    HUD_STATE_UNRECOGNIZED,
    HUD_INFO_SECONDS,
    HUD_SECOND_ATTEMPT_MIN_VISIBLE_SECONDS,
    hud_error_detail_frame,
    hud_wrapped_error_text,
    hud_background_fill_frame,
    hud_background_progress_colors_for_state,
    hud_background_progress_fraction,
    hud_background_progress_visible_for_state,
    hud_clamped_processing_seconds,
    hud_estimated_processing_seconds,
    hud_frame_near_rect,
    hud_label_for_state,
    hud_label_frame,
    hud_pulse_fraction,
    hud_recording_timer_label,
    hud_resolved_style_for_state,
    hud_size_for_state,
    hud_style_for_state,
    hud_timer_label_for_state,
    hud_timer_label_width,
    hud_timer_label_frame,
    hud_updated_processing_estimate_scale,
)
from dictation_language import DICTATION_LANGUAGE_ENGLISH, DICTATION_LANGUAGE_ENGLISH_RUSSIAN


class DictationFeedbackTests(unittest.TestCase):
    def test_visible_error_hud_is_logged_with_full_message(self):
        messages = []
        feedback = DictationFeedback(log=messages.append)
        feedback._show_hud = Mock(return_value=True)
        with patch("dictation_feedback.on_main_thread", side_effect=lambda action: action()):
            feedback.show_error("Timed out", "Paste completed.\nCheck the response.")
        self.assertTrue(any("title='Timed out'" in message and
                            "detail='Paste completed.\\nCheck the response.'" in message
                            for message in messages))

    def test_hidden_error_hud_is_not_logged_as_visible(self):
        messages = []
        feedback = DictationFeedback(log=messages.append)
        feedback._show_hud = Mock(return_value=False)
        with patch("dictation_feedback.on_main_thread", side_effect=lambda action: action()):
            feedback.show_error("Timed out", "No panel")
        self.assertFalse(any("[user_notice]" in message for message in messages))

    def test_queuing_hud_is_static_and_has_no_progress_fill(self):
        feedback = DictationFeedback()
        feedback._show_hud = Mock(return_value=True)
        with patch("dictation_feedback.on_main_thread", side_effect=lambda action: action()):
            feedback.show_queuing()
        self.assertEqual(feedback._show_hud.call_args.args[0], HUD_STATE_QUEUING)
        self.assertFalse(feedback._show_hud.call_args.kwargs["animated"])
        self.assertFalse(hud_background_progress_visible_for_state(HUD_STATE_QUEUING))
        self.assertIn("Queuing", hud_label_for_state(HUD_STATE_QUEUING))

    def test_error_height_fits_the_actual_detail_without_extra_lines(self):
        for detail_height in (15.0, 30.0, 45.0):
            with self.subTest(detail_height=detail_height):
                width, height = hud_size_for_state(HUD_STATE_ERROR, error_detail_height=detail_height)
                self.assertEqual(height, 40.0 + detail_height)
                self.assertEqual(hud_error_detail_frame(width, height)[3], detail_height)

    def test_error_title_and_detail_do_not_overlap(self):
        width, height = hud_size_for_state(HUD_STATE_ERROR)
        title = hud_label_frame(width=width, height=height, error=True)
        detail = hud_error_detail_frame(width, height)
        self.assertLessEqual(detail[1] + detail[3], title[1])
        self.assertLessEqual(title[1] + title[3], height)
        self.assertLessEqual(title[0] + title[2], width)

    def test_error_hud_clamps_to_narrow_screen(self):
        x, y, width, height = hud_frame_near_rect((319, 190, 1, 1), (0, 0, 320, 200),
                                                size=hud_size_for_state(HUD_STATE_ERROR))
        self.assertGreaterEqual(x, 0)
        self.assertGreaterEqual(y, 0)
        self.assertLessEqual(x + width, 320)
        self.assertLessEqual(y + height, 200)

    def test_error_text_wraps_and_bounds_long_words_and_messages(self):
        for text in ("Please repeat the phrase.", "W" * 1000, "Connection error. " * 200):
            result = hud_wrapped_error_text(text, max_width=30, max_lines=3, measure=len)
            self.assertLessEqual(len(result.splitlines()), 3)
            self.assertTrue(all(len(line) <= 30 for line in result.splitlines()))
        self.assertEqual(hud_wrapped_error_text("one two three", max_width=7, max_lines=3, measure=len),
                         "one two\nthree")

    def test_error_message_stays_with_its_generation_and_cannot_replace_new_listening(self):
        pending = []
        feedback = DictationFeedback()
        feedback._show_hud = Mock()
        with patch("dictation_feedback.on_main_thread", side_effect=pending.append):
            feedback.show_error("Old error", "Old detail")
            feedback.show_listening()
        for callback in pending:
            callback()
        feedback._show_hud.assert_called_once()
        self.assertEqual(feedback._show_hud.call_args.args[0], HUD_STATE_LISTENING)
        self.assertIsNone(feedback._show_hud.call_args.kwargs["error_detail"])

    def test_neutral_outcomes_are_compact_and_auto_hide(self):
        feedback = DictationFeedback()
        feedback._request_state = Mock()
        for show, state, label in (
            (feedback.show_no_speech, HUD_STATE_NO_SPEECH, "No speech heard"),
            (feedback.show_unrecognized, HUD_STATE_UNRECOGNIZED, "Speech not recognized"),
        ):
            with self.subTest(state=state):
                feedback._request_state.reset_mock()
                show()
                options = {"animated": False, "auto_hide_seconds": HUD_INFO_SECONDS}
                if state == HUD_STATE_UNRECOGNIZED:
                    options["respect_second_attempt_minimum"] = True
                feedback._request_state.assert_called_once_with(state, **options)
                self.assertEqual(hud_label_for_state(state), label)
                width, height = hud_size_for_state(state)
                self.assertEqual(height, 30.0)
                self.assertLessEqual(width, 188.0)
                self.assertFalse(hud_background_progress_visible_for_state(state))
                self.assertNotEqual(hud_style_for_state(state), hud_style_for_state(HUD_STATE_ERROR))

        feedback._request_state.reset_mock()
        feedback.show_unrecognized(auto_hide_seconds=2.0)
        feedback._request_state.assert_called_once_with(
            HUD_STATE_UNRECOGNIZED, animated=False, auto_hide_seconds=2.0,
            respect_second_attempt_minimum=True,
        )

    def test_queued_neutral_outcome_cannot_replace_new_listening(self):
        pending = []
        feedback = DictationFeedback()
        feedback._show_hud = Mock()
        with patch("dictation_feedback.on_main_thread", side_effect=pending.append):
            feedback.show_unrecognized()
            feedback.show_listening()
        for callback in pending:
            callback()
        feedback._show_hud.assert_called_once()
        self.assertEqual(feedback._show_hud.call_args.args[0], HUD_STATE_LISTENING)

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

    def test_listening_timer_is_separate_from_flag_label(self):
        self.assertEqual(
            hud_label_for_state(
                HUD_STATE_LISTENING,
                language_mode=DICTATION_LANGUAGE_ENGLISH_RUSSIAN,
                recording_elapsed_seconds=65.8,
            ),
            "🎙 Listening... 🇺🇸🇷🇺",
        )
        self.assertEqual(
            hud_timer_label_for_state(
                HUD_STATE_LISTENING,
                recording_elapsed_seconds=65.8,
            ),
            "| 1:05",
        )

    def test_recording_timer_label_clamps_and_pads_seconds(self):
        self.assertEqual(hud_recording_timer_label(-1.0), "0:00")
        self.assertEqual(hud_recording_timer_label(7.8), "0:07")
        self.assertEqual(hud_recording_timer_label(125.0), "2:05")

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

    def test_hud_label_distinguishes_restarting(self):
        self.assertEqual(hud_label_for_state(HUD_STATE_RESTARTING), "🎙 Restarting...")

    def test_hud_label_distinguishes_loading(self):
        self.assertEqual(hud_label_for_state(HUD_STATE_LOADING), "🎙 Loading...")

    def test_show_restarting_requests_restart_state(self):
        feedback = DictationFeedback()
        calls = []
        feedback._request_state = lambda state, **kwargs: calls.append((state, kwargs))

        feedback.show_restarting()

        self.assertEqual(calls, [(HUD_STATE_RESTARTING, {})])

    def test_show_loading_requests_loading_state(self):
        feedback = DictationFeedback()
        calls = []
        feedback._request_state = lambda state, **kwargs: calls.append((state, kwargs))

        feedback.show_loading()

        self.assertEqual(calls, [(HUD_STATE_LOADING, {})])

    def test_show_processing_passes_expected_seconds_to_state_request(self):
        feedback = DictationFeedback()
        calls = []
        feedback._request_state = lambda state, **kwargs: calls.append((state, kwargs))

        feedback.show_processing(expected_seconds=4.2)

        self.assertEqual(
            calls,
            [(HUD_STATE_PROCESSING, {
                "processing_expected_seconds": 4.2,
                "animated": True,
                "auto_hide_seconds": None,
            })],
        )

    def test_show_processing_can_disable_animation_for_short_dictation(self):
        feedback = DictationFeedback()
        calls = []
        feedback._request_state = lambda state, **kwargs: calls.append((state, kwargs))

        feedback.show_processing(expected_seconds=1.5, animated=False)

        self.assertEqual(
            calls,
            [(HUD_STATE_PROCESSING, {
                "processing_expected_seconds": 1.5,
                "animated": False,
                "auto_hide_seconds": None,
            })],
        )

    def test_second_attempt_uses_compact_static_hud_without_progress(self):
        feedback = DictationFeedback()
        feedback._request_state = Mock()
        feedback.show_processing(expected_seconds=4.2, second_attempt=True)
        feedback._request_state.assert_called_once_with(
            HUD_STATE_SECOND_ATTEMPT,
            processing_expected_seconds=None,
            animated=False,
            auto_hide_seconds=None,
        )
        self.assertEqual(hud_label_for_state(HUD_STATE_SECOND_ATTEMPT), "✍️ Second attempt...")
        self.assertEqual(hud_style_for_state(HUD_STATE_SECOND_ATTEMPT),
                         hud_style_for_state(HUD_STATE_PROCESSING))
        self.assertFalse(hud_background_progress_visible_for_state(HUD_STATE_SECOND_ATTEMPT))
        width, height = hud_size_for_state(HUD_STATE_SECOND_ATTEMPT)
        self.assertLessEqual(width, 188.0)
        self.assertEqual(height, 30.0)
        feedback._prepare_processing_progress(HUD_STATE_SECOND_ATTEMPT, 4.2)
        self.assertIsNone(feedback._processing_started_at)

    def test_second_attempt_request_does_not_wait_for_main_thread(self):
        pending = []
        feedback = DictationFeedback()
        feedback._show_hud = Mock()
        with patch("dictation_feedback.on_main_thread", side_effect=pending.append):
            feedback.show_processing(second_attempt=True)
        self.assertEqual(len(pending), 1)
        feedback._show_hud.assert_not_called()

    def test_fast_second_attempt_stays_visible_without_delaying_hide_request(self):
        pending = []
        feedback = DictationFeedback()
        feedback._show_hud = Mock(return_value=True)
        feedback._hide_hud = Mock()
        with patch("dictation_feedback.on_main_thread", side_effect=pending.append), patch(
            "dictation_feedback.threading.Timer"
        ) as timer_factory:
            feedback.show_processing(second_attempt=True)
            self.assertTrue(feedback.hide_processing(respect_second_attempt_minimum=True))
            self.assertEqual(len(pending), 1)
            pending.pop(0)()
            feedback._show_hud.assert_called_once()
            self.assertEqual(feedback._show_hud.call_args.args[0], HUD_STATE_SECOND_ATTEMPT)
            self.assertEqual(len(pending), 0)
            feedback._hide_hud.assert_not_called()
            delay, timeout = timer_factory.call_args.args
            self.assertGreater(delay, 0.0)
            self.assertLessEqual(delay, HUD_SECOND_ATTEMPT_MIN_VISIBLE_SECONDS)
            timer_factory.return_value.start.assert_called_once()
            timeout()
            pending.pop(0)()
            pending.pop(0)()
            feedback._hide_hud.assert_called_once()

    def test_second_attempt_neutral_outcome_waits_for_blink(self):
        pending = []
        feedback = DictationFeedback()
        feedback._show_hud = Mock(return_value=True)
        with patch("dictation_feedback.on_main_thread", side_effect=pending.append), patch(
            "dictation_feedback.threading.Timer"
        ) as timer_factory:
            feedback.show_processing(second_attempt=True)
            feedback.show_unrecognized()
            pending.pop(0)()
            self.assertEqual(feedback._show_hud.call_count, 1)
            timer_factory.call_args.args[1]()
            pending.pop(0)()
            pending.pop(0)()
            self.assertEqual(feedback._show_hud.call_count, 2)
            self.assertEqual(feedback._show_hud.call_args.args[0], HUD_STATE_UNRECOGNIZED)

    def test_slow_second_attempt_has_no_additional_visual_hold(self):
        pending = []
        feedback = DictationFeedback()
        feedback._show_hud = Mock(return_value=True)
        feedback._hide_hud = Mock()
        with patch("dictation_feedback.on_main_thread", side_effect=pending.append), patch(
            "dictation_feedback.threading.Timer"
        ) as timer_factory:
            feedback.show_processing(second_attempt=True)
            pending.pop(0)()
            feedback._second_attempt_shown_at -= 1.0
            feedback.hide_processing(respect_second_attempt_minimum=True)
            self.assertEqual(timer_factory.call_args.args[0], 0.0)
            timer_factory.call_args.args[1]()
            pending.pop(0)()
            pending.pop(0)()
            feedback._hide_hud.assert_called_once()

    def test_second_attempt_cancellation_preempts_pending_blink(self):
        pending = []
        feedback = DictationFeedback()
        feedback._show_hud = Mock(return_value=True)
        feedback._hide_hud = Mock()
        with patch("dictation_feedback.on_main_thread", side_effect=pending.append):
            feedback.show_processing(second_attempt=True)
            feedback.hide_processing(respect_second_attempt_minimum=True)
            feedback.hide_processing()
            while pending:
                pending.pop(0)()
        feedback._show_hud.assert_not_called()
        feedback._hide_hud.assert_called_once()

    def test_new_recording_preempts_visible_second_attempt_and_its_timer(self):
        pending = []
        feedback = DictationFeedback()
        feedback._show_hud = Mock(return_value=True)
        with patch("dictation_feedback.on_main_thread", side_effect=pending.append), patch(
            "dictation_feedback.threading.Timer"
        ) as timer_factory:
            feedback.show_processing(second_attempt=True)
            feedback.hide_processing(respect_second_attempt_minimum=True)
            pending.pop(0)()
            timeout = timer_factory.call_args.args[1]
            feedback.show_listening()
            timer_factory.return_value.cancel.assert_called_once()
            timeout()
            while pending:
                pending.pop(0)()
        self.assertEqual(
            [call.args[0] for call in feedback._show_hud.call_args_list],
            [HUD_STATE_SECOND_ATTEMPT, HUD_STATE_LISTENING],
        )

    def test_second_attempt_render_failure_does_not_hold_terminal_state(self):
        pending = []
        feedback = DictationFeedback()
        feedback._show_hud = Mock(return_value=False)
        feedback._hide_hud = Mock()
        with patch("dictation_feedback.on_main_thread", side_effect=pending.append), patch(
            "dictation_feedback.threading.Timer"
        ) as timer_factory:
            feedback.show_processing(second_attempt=True)
            feedback.hide_processing(respect_second_attempt_minimum=True)
            while pending:
                pending.pop(0)()
        timer_factory.assert_not_called()
        feedback._hide_hud.assert_called_once()

    def test_auto_hide_uses_generation_and_does_not_hide_new_hud(self):
        feedback = DictationFeedback()
        feedback._hide_hud = Mock()
        with patch("dictation_feedback.threading.Timer") as timer_factory, patch(
            "dictation_feedback.on_main_thread", side_effect=lambda action: action()
        ):
            feedback._generation = 1
            feedback._schedule_auto_hide(0.5)
            old_timeout = timer_factory.call_args.args[1]
            self.assertEqual(timer_factory.call_args.args[0], 0.5)
            timer_factory.return_value.start.assert_called_once()

            feedback._generation = 2
            old_timeout()
            feedback._hide_hud.assert_not_called()

            feedback._schedule_auto_hide(0.5)
            timer_factory.call_args.args[1]()
            feedback._hide_hud.assert_called_once()

    def test_hiding_hud_cancels_pending_auto_hide(self):
        feedback = DictationFeedback()
        timer = Mock()
        feedback._auto_hide_timer = timer

        feedback._hide_hud()

        timer.cancel.assert_called_once()
        self.assertIsNone(feedback._auto_hide_timer)

    def test_hide_processing_can_complete_before_hiding(self):
        feedback = DictationFeedback()
        calls = []
        feedback._request_state = lambda state, **kwargs: calls.append((state, kwargs))

        feedback.hide_processing(complete=True)

        self.assertEqual(calls, [(None, {
            "complete": True, "wait": False, "timeout": 0.25,
            "respect_second_attempt_minimum": False,
        })])

    def test_hide_processing_can_wait_until_main_thread_hide_applies(self):
        feedback = DictationFeedback()
        calls = []
        feedback._apply_state = lambda *args, **kwargs: calls.append((args, kwargs))

        completed = feedback.hide_processing(wait=True)

        self.assertTrue(completed)
        self.assertEqual(len(calls), 1)
        args, kwargs = calls[0]
        self.assertEqual(args[:3], (None, 1, DICTATION_LANGUAGE_ENGLISH))
        self.assertFalse(kwargs["complete"])
        self.assertIn("request_started_at", kwargs)

    def test_request_state_passes_timing_to_apply_state(self):
        feedback = DictationFeedback()
        calls = []
        feedback._apply_state = lambda *args, **kwargs: calls.append((args, kwargs))

        feedback.show_listening()

        self.assertEqual(len(calls), 1)
        _, kwargs = calls[0]
        self.assertIn("request_started_at", kwargs)
        self.assertIsInstance(kwargs["request_started_at"], float)

    def test_hud_label_frame_keeps_text_vertically_centered_inside_panel(self):
        frame = hud_label_frame(width=188.0, height=30.0)

        self.assertEqual(frame, (12.0, 3.0, 160.4, 20.0))

    def test_hud_label_frame_reserves_space_for_separate_timer(self):
        timer_width = hud_timer_label_width("| 1:05")
        label = hud_label_frame(
            width=196.0,
            height=30.0,
            timer_visible=True,
            timer_width=timer_width,
        )
        timer = hud_timer_label_frame(width=196.0, height=30.0, timer_width=timer_width)

        self.assertEqual(label, (12.0, 3.0, 128.4, 20.0))
        self.assertEqual(timer, (148.4, 3.0, 32.0, 20.0))
        self.assertAlmostEqual(196.0 - timer[0] - timer[2], HUD_TRAILING_PADDING)

    def test_hud_size_keeps_listening_and_processing_labels_inside_panel(self):
        listening = hud_size_for_state(HUD_STATE_LISTENING)
        listening_with_timer = hud_size_for_state(
            HUD_STATE_LISTENING,
            language_mode=DICTATION_LANGUAGE_ENGLISH_RUSSIAN,
            recording_elapsed_seconds=65.0,
        )
        processing = hud_size_for_state(HUD_STATE_PROCESSING)

        self.assertEqual(listening[1], 30.0)
        self.assertEqual(listening_with_timer[1], 30.0)
        self.assertEqual(processing[1], 30.0)
        self.assertLessEqual(listening[0], 188.0)
        self.assertLessEqual(listening_with_timer[0], 196.0)
        self.assertLessEqual(processing[0], 188.0)

    def test_hud_style_includes_base_and_pulse_colors(self):
        style = hud_style_for_state(HUD_STATE_LISTENING)

        self.assertIn("background", style)
        self.assertIn("background_pulse", style)
        self.assertIn("border", style)
        self.assertIn("border_pulse", style)
        self.assertEqual(len(style["background"]), 4)
        self.assertEqual(len(style["border_pulse"]), 4)

    def test_restart_hud_uses_noticeable_amber_palette(self):
        style = hud_style_for_state(HUD_STATE_RESTARTING)

        self.assertGreater(style["background"][0], style["background"][2])
        self.assertGreater(style["background"][1], style["background"][2])
        self.assertGreater(style["border"][0], 0.9)
        self.assertGreater(style["border"][1], 0.6)

    def test_loading_hud_uses_neutral_green_teal_palette(self):
        style = hud_style_for_state(HUD_STATE_LOADING)

        self.assertGreater(style["background"][1], style["background"][0])
        self.assertGreater(style["background"][1], style["background"][2])
        self.assertGreater(style["border"][1], style["border"][0])

    def test_background_progress_is_only_visible_while_processing(self):
        self.assertFalse(hud_background_progress_visible_for_state(HUD_STATE_LISTENING))
        self.assertTrue(hud_background_progress_visible_for_state(HUD_STATE_PROCESSING))
        self.assertFalse(hud_background_progress_visible_for_state(HUD_STATE_RESTARTING))

    def test_processing_background_progress_runs_light_to_dark(self):
        style = hud_style_for_state(HUD_STATE_PROCESSING)

        self.assertIn("background_progress_base", style)
        self.assertIn("background_progress_fill", style)
        self.assertGreater(
            sum(style["background_progress_base"][:3]),
            sum(style["background_progress_fill"][:3]),
        )
        self.assertGreater(style["background_progress_fill"][0], 0.35)

    def test_processing_background_progress_changes_with_pulse(self):
        base = hud_background_progress_colors_for_state(HUD_STATE_PROCESSING, pulse_fraction=0.0)
        pulse = hud_background_progress_colors_for_state(HUD_STATE_PROCESSING, pulse_fraction=1.0)

        self.assertIsNone(hud_background_progress_colors_for_state(HUD_STATE_LISTENING))
        self.assertNotEqual(base, pulse)
        self.assertGreater(sum(base[0][:3]), sum(base[1][:3]))
        self.assertGreater(sum(pulse[0][:3]), sum(pulse[1][:3]))

    def test_estimated_processing_seconds_scales_with_audio_duration(self):
        short = hud_estimated_processing_seconds(4.0)
        medium = hud_estimated_processing_seconds(20.0)
        half_minute = hud_estimated_processing_seconds(30.0)
        long = hud_estimated_processing_seconds(60.0)

        self.assertAlmostEqual(short, 3.93)
        self.assertAlmostEqual(medium, 7.11)
        self.assertAlmostEqual(half_minute, 8.71)
        self.assertAlmostEqual(long, 17.31)
        self.assertGreater(medium, short)
        self.assertLess(half_minute, 9.0)
        self.assertGreater(long, medium)
        self.assertLess(long, 20.0)
        self.assertLessEqual(long, 90.0)

    def test_updated_processing_estimate_scale_tracks_recent_elapsed_time(self):
        slower = hud_updated_processing_estimate_scale(1.0, 6.0, 9.0)
        faster = hud_updated_processing_estimate_scale(1.0, 8.0, 4.0)

        self.assertGreater(slower, 1.0)
        self.assertLessEqual(slower, 1.35)
        self.assertLess(faster, 1.0)
        self.assertGreaterEqual(faster, 0.75)

    def test_clamped_processing_seconds_keeps_estimate_in_bounds(self):
        self.assertEqual(hud_clamped_processing_seconds(0.1), 1.0)
        self.assertEqual(hud_clamped_processing_seconds(120.0), 90.0)

    def test_background_progress_fraction_moves_left_to_right_without_restarting(self):
        fractions = [
            hud_background_progress_fraction(elapsed, expected_seconds=4.0)
            for elapsed in (0.0, 1.0, 2.0, 4.0, 8.0)
        ]

        self.assertEqual(fractions[0], 0.0)
        self.assertLess(fractions[0], fractions[1])
        self.assertLess(fractions[1], fractions[2])
        self.assertEqual(fractions[3], 0.99)
        self.assertEqual(fractions[4], 0.99)

    def test_background_fill_frame_uses_whole_hud_height(self):
        frame = hud_background_fill_frame(188.0, 30.0, 0.5)

        self.assertEqual(frame, (2.0, 2.0, 92.0, 26.0))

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

    def test_processing_hud_starts_pulse_timer(self):
        feedback = DictationFeedback()

        feedback._start_pulse(HUD_STATE_PROCESSING)

        self.assertIsNotNone(feedback._pulse_timer)
        feedback._hide_hud()

if __name__ == "__main__":
    unittest.main()
