import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from dictation_debug import DICTATION_DEBUG_SETTINGS_KEY, DICTATION_DEBUG_USER_SET_SETTINGS_KEY


class AppSettingsStoreTests(unittest.TestCase):
    def test_loads_legacy_settings_when_split_files_do_not_exist(self):
        from app_settings import load_app_settings

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "settings.json").write_text(
                json.dumps({
                    "dictation_input_index": 1,
                    "live_quality": "custom",
                    "prompt_glossary_terms": ["Anthropic"],
                }),
                encoding="utf-8",
            )

            settings = load_app_settings(root)

        self.assertEqual(settings["dictation_input_index"], 1)
        self.assertEqual(settings["live_quality"], "custom")
        self.assertEqual(settings["prompt_glossary_terms"], ["Anthropic"])

    def test_save_writes_domain_split_files(self):
        from app_settings import (
            DICTATION_SETTINGS_NAME,
            LIVE_SETTINGS_NAME,
            SHARED_SETTINGS_NAME,
            save_app_settings,
        )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_app_settings(root, {
                "dictation_input_index": 2,
                "dictation_input_device": {"name": "USB Microphone", "hostapi": "Core Audio"},
                "dictation_model_key": "turbo",
                DICTATION_DEBUG_SETTINGS_KEY: True,
                DICTATION_DEBUG_USER_SET_SETTINGS_KEY: True,
                "model": "large-v3",
                "live_quality": "balanced",
                "live_chunk_seconds": 4.0,
                "prompt_glossary_terms": ["BlackHole"],
            })

            dictation = json.loads((root / DICTATION_SETTINGS_NAME).read_text())
            live = json.loads((root / LIVE_SETTINGS_NAME).read_text())
            shared = json.loads((root / SHARED_SETTINGS_NAME).read_text())

        self.assertEqual(dictation["dictation_input_index"], 2)
        self.assertEqual(dictation["dictation_input_device"]["name"], "USB Microphone")
        self.assertEqual(dictation["dictation_model_key"], "turbo")
        self.assertTrue(dictation[DICTATION_DEBUG_SETTINGS_KEY])
        self.assertTrue(dictation[DICTATION_DEBUG_USER_SET_SETTINGS_KEY])
        self.assertEqual(live["model"], "large-v3")
        self.assertEqual(live["live_quality"], "balanced")
        self.assertEqual(live["live_chunk_seconds"], 4.0)
        self.assertEqual(shared["prompt_glossary_terms"], ["BlackHole"])

    def test_save_keeps_dictation_processing_stats_in_dictation_settings(self):
        from app_settings import (
            DICTATION_SETTINGS_NAME,
            LIVE_SETTINGS_NAME,
            save_app_settings,
        )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_app_settings(root, {
                "dictation_processing_stats": {
                    "turbo": {
                        "estimate_scale": 0.42,
                        "sample_count": 3,
                    }
                },
                "dictation_processing_stats_version": 2,
                "dictation_processed_requests": 2275,
                "live_processing_stats": {
                    "diarization": {
                        "duration_ratio": 0.25,
                    }
                },
            })

            dictation = json.loads((root / DICTATION_SETTINGS_NAME).read_text())
            live = json.loads((root / LIVE_SETTINGS_NAME).read_text())

        self.assertIn("dictation_processing_stats", dictation)
        self.assertNotIn("dictation_processing_stats", live)
        self.assertEqual(dictation["dictation_processing_stats_version"], 2)
        self.assertEqual(dictation["dictation_processed_requests"], 2275)
        self.assertNotIn("dictation_processed_requests", live)
        self.assertIn("live_processing_stats", live)

    def test_processed_request_count_rejects_invalid_or_negative_values(self):
        from app_settings import normalized_processed_requests

        self.assertEqual(normalized_processed_requests("2275"), 2275)
        for value in (None, True, -3, "not a number"):
            self.assertEqual(normalized_processed_requests(value), 0)

    def test_split_files_override_legacy_settings(self):
        from app_settings import DICTATION_SETTINGS_NAME, load_app_settings

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "settings.json").write_text(
                json.dumps({"dictation_input_index": 1, "live_quality": "custom"}),
                encoding="utf-8",
            )
            (root / DICTATION_SETTINGS_NAME).write_text(
                json.dumps({"dictation_input_index": 4}),
                encoding="utf-8",
            )

            settings = load_app_settings(root)

        self.assertEqual(settings["dictation_input_index"], 4)
        self.assertEqual(settings["live_quality"], "custom")

    def test_primary_settings_override_legacy_root(self):
        from app_settings import DICTATION_SETTINGS_NAME, load_app_settings

        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            legacy = base / "legacy"
            primary = base / "primary"
            legacy.mkdir()
            primary.mkdir()
            (legacy / "settings.json").write_text(
                json.dumps({"dictation_input_index": 1, "audio_mode": "mute"}),
                encoding="utf-8",
            )
            (primary / DICTATION_SETTINGS_NAME).write_text(
                json.dumps({"dictation_input_index": 5}),
                encoding="utf-8",
            )

            settings = load_app_settings(primary, legacy_root=legacy)

        self.assertEqual(settings["dictation_input_index"], 5)
        self.assertEqual(settings["audio_mode"], "mute")


if __name__ == "__main__":
    unittest.main()
