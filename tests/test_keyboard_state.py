import unittest

from keyboard_state import (
    LEFT_OPTION_KEY_CODE,
    OPTION_KEY_CODES,
    RIGHT_OPTION_KEY_CODE,
    SHIFT_KEY_CODES,
    any_key_is_pressed,
    should_cancel_before_capture_ready,
    should_continue_dictation_recording,
)


class KeyboardStateTests(unittest.TestCase):
    def test_should_continue_recording_while_key_is_down(self):
        self.assertTrue(should_continue_dictation_recording(
            recording=True,
            key_pressed=True,
            elapsed_seconds=1.0,
            max_seconds=10.0,
        ))

    def test_should_stop_when_recording_flag_is_clear(self):
        self.assertFalse(should_continue_dictation_recording(
            recording=False,
            key_pressed=True,
            elapsed_seconds=1.0,
            max_seconds=10.0,
        ))

    def test_should_cancel_before_capture_ready_when_key_is_already_up(self):
        self.assertTrue(should_cancel_before_capture_ready(
            recording=True,
            key_pressed=False,
        ))

    def test_should_not_cancel_before_capture_ready_when_key_state_is_unknown(self):
        self.assertFalse(should_cancel_before_capture_ready(
            recording=True,
            key_pressed=None,
        ))

    def test_should_not_cancel_before_capture_ready_when_not_recording(self):
        self.assertFalse(should_cancel_before_capture_ready(
            recording=False,
            key_pressed=False,
        ))

    def test_initial_physical_key_false_does_not_stop_recording(self):
        self.assertTrue(should_continue_dictation_recording(
            recording=True,
            key_pressed=False,
            elapsed_seconds=1.0,
            max_seconds=10.0,
        ))

    def test_should_stop_when_seen_physical_key_is_confirmed_up(self):
        self.assertFalse(should_continue_dictation_recording(
            recording=True,
            key_pressed=False,
            elapsed_seconds=1.0,
            max_seconds=10.0,
            physical_key_seen_down=True,
            key_up_elapsed_seconds=0.25,
            release_confirm_seconds=0.2,
        ))

    def test_should_wait_for_release_confirmation(self):
        self.assertTrue(should_continue_dictation_recording(
            recording=True,
            key_pressed=False,
            elapsed_seconds=1.0,
            max_seconds=10.0,
            physical_key_seen_down=True,
            key_up_elapsed_seconds=0.05,
            release_confirm_seconds=0.2,
        ))

    def test_should_ignore_physical_key_false_during_grace_period(self):
        self.assertTrue(should_continue_dictation_recording(
            recording=True,
            key_pressed=False,
            elapsed_seconds=0.1,
            max_seconds=10.0,
            key_state_grace_seconds=0.75,
            physical_key_seen_down=True,
            key_up_elapsed_seconds=0.25,
            release_confirm_seconds=0.2,
        ))

    def test_unknown_key_state_keeps_recording_until_timeout(self):
        self.assertTrue(should_continue_dictation_recording(
            recording=True,
            key_pressed=None,
            elapsed_seconds=1.0,
            max_seconds=10.0,
        ))
        self.assertFalse(should_continue_dictation_recording(
            recording=True,
            key_pressed=None,
            elapsed_seconds=10.0,
            max_seconds=10.0,
        ))

    def test_any_key_is_pressed_returns_true_when_one_key_is_down(self):
        states = {54: False, 55: True}

        self.assertTrue(any_key_is_pressed(
            (54, 55),
            reader=lambda key_code, state_id=None: states[key_code],
        ))

    def test_any_key_is_pressed_returns_none_when_state_is_unknown(self):
        states = {54: False, 55: None}

        self.assertIsNone(any_key_is_pressed(
            (54, 55),
            reader=lambda key_code, state_id=None: states[key_code],
        ))

    def test_any_key_is_pressed_returns_false_when_all_keys_are_up(self):
        states = {54: False, 55: False}

        self.assertFalse(any_key_is_pressed(
            (54, 55),
            reader=lambda key_code, state_id=None: states[key_code],
        ))

    def test_shift_key_codes_cover_left_and_right_shift(self):
        self.assertEqual(SHIFT_KEY_CODES, (56, 60))

    def test_option_key_codes_cover_left_and_right_option(self):
        self.assertEqual(LEFT_OPTION_KEY_CODE, 58)
        self.assertEqual(RIGHT_OPTION_KEY_CODE, 61)
        self.assertEqual(OPTION_KEY_CODES, (58, 61))


if __name__ == "__main__":
    unittest.main()
