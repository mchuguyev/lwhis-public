import unittest

from input_devices import (
    default_dictation_input_index,
    default_live_input_index,
    input_device_name,
    live_capture_device_selection,
    live_microphone_input_index,
    normalize_input_index,
)


class InputDeviceTests(unittest.TestCase):
    def setUp(self):
        self.devices = [
            {"name": "MacBook Pro Speakers", "max_input_channels": 0},
            {"name": "MacBook Pro Microphone", "max_input_channels": 1},
            {"name": "BlackHole 2ch", "max_input_channels": 2},
            {"name": "HIFI USB AUDIO", "max_input_channels": 0},
        ]

    def test_live_defaults_to_blackhole_when_available(self):
        self.assertEqual(default_live_input_index(self.devices, dictation_input_index=1), 2)

    def test_live_falls_back_to_dictation_input_without_blackhole(self):
        devices = self.devices[:2]
        self.assertEqual(default_live_input_index(devices, dictation_input_index=1), 1)

    def test_invalid_or_output_only_input_index_is_normalized_to_default(self):
        self.assertIsNone(normalize_input_index(self.devices, None))
        self.assertIsNone(normalize_input_index(self.devices, 99))
        self.assertIsNone(normalize_input_index(self.devices, 0))
        self.assertEqual(normalize_input_index(self.devices, 1), 1)

    def test_input_device_name_ignores_invalid_or_output_only_devices(self):
        self.assertEqual(input_device_name(self.devices, None), "Default")
        self.assertEqual(input_device_name(self.devices, 0), "Default")
        self.assertEqual(input_device_name(self.devices, 2), "BlackHole 2ch")

    def test_dictation_keeps_non_blackhole_saved_input(self):
        self.assertEqual(default_dictation_input_index(self.devices, preferred_index=1), 1)

    def test_dictation_migrates_legacy_blackhole_input_to_microphone(self):
        self.assertEqual(default_dictation_input_index(self.devices, preferred_index=2), 1)

    def test_dictation_falls_back_to_first_non_blackhole_input(self):
        devices = [
            {"name": "BlackHole 2ch", "max_input_channels": 2},
            {"name": "USB Audio Interface", "max_input_channels": 2},
        ]
        self.assertEqual(default_dictation_input_index(devices, preferred_index=0), 1)

    def test_live_microphone_recovers_when_saved_index_is_missing(self):
        self.assertEqual(
            live_microphone_input_index(
                self.devices,
                dictation_input_index=None,
                live_input_index=2,
                include_microphone=True,
            ),
            1,
        )

    def test_live_microphone_is_none_when_disabled(self):
        self.assertIsNone(
            live_microphone_input_index(
                self.devices,
                dictation_input_index=1,
                live_input_index=2,
                include_microphone=False,
            )
        )

    def test_live_capture_selection_keeps_live_input_and_resolves_microphone(self):
        selection = live_capture_device_selection(
            self.devices,
            live_input_index=2,
            live_input_name="BlackHole 2ch",
            dictation_input_index=1,
            include_microphone=True,
        )

        self.assertEqual(selection["input_device_index"], 2)
        self.assertEqual(selection["input_device_name"], "BlackHole 2ch")
        self.assertEqual(selection["microphone_input_device_index"], 1)
        self.assertEqual(selection["microphone_input_device_name"], "MacBook Pro Microphone")


if __name__ == "__main__":
    unittest.main()
