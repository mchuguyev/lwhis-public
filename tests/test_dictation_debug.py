import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from dictation_debug import (
    DICTATION_DEBUG_MAX_ENTRIES,
    DictationDebugStore,
    default_dictation_debug_root,
    dictation_audio_quality_metrics,
    dictation_debug_enabled_from_settings,
    json_safe,
)


class DictationDebugStoreTests(unittest.TestCase):
    def test_saves_audio_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = DictationDebugStore(
                root=Path(tmp),
                max_entries=5,
                now=lambda: "2026-06-22T19:55:03+06:00",
            )

            folder = store.save(
                audio=np.array([0.0, 0.5, -0.5], dtype=np.float32),
                sample_rate=16000,
                metadata={"text": "hello", "beam_size": 3},
            )

            self.assertEqual(folder.name, "2026-06-22_19-55-03")
            self.assertTrue((folder / "audio.wav").exists())
            payload = json.loads((folder / "metadata.json").read_text())
            self.assertEqual(payload["text"], "hello")
            self.assertEqual(payload["beam_size"], 3)
            with wave.open(str(folder / "audio.wav"), "rb") as wav:
                self.assertEqual(wav.getframerate(), 16000)
                self.assertEqual(wav.getnchannels(), 1)
                self.assertEqual(wav.getnframes(), 3)

    def test_keeps_only_newest_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            counter = {"value": 0}

            def now():
                counter["value"] += 1
                return f"2026-06-22T19:55:{counter['value']:02d}+06:00"

            store = DictationDebugStore(
                root=Path(tmp),
                max_entries=3,
                now=now,
            )

            for i in range(5):
                store.save(
                    audio=np.zeros(2, dtype=np.float32),
                    sample_rate=16000,
                    metadata={"index": i},
                )

            self.assertEqual(
                [path.name for path in sorted(Path(tmp).iterdir())],
                [
                    "2026-06-22_19-55-03",
                    "2026-06-22_19-55-04",
                    "2026-06-22_19-55-05",
                ],
            )

    def test_json_safe_converts_numpy_values(self):
        payload = json_safe({
            "float": np.float32(0.5),
            "array": np.array([1, 2], dtype=np.int64),
        })

        self.assertEqual(payload, {"float": 0.5, "array": [1, 2]})

    def test_debug_capture_defaults_off_and_requires_explicit_user_opt_in(self):
        self.assertFalse(dictation_debug_enabled_from_settings({}))
        self.assertFalse(dictation_debug_enabled_from_settings({"dictation_debug_capture": True}))
        self.assertFalse(dictation_debug_enabled_from_settings({"dictation_debug_capture": False}))
        self.assertTrue(dictation_debug_enabled_from_settings({
            "dictation_debug_capture": True,
            "dictation_debug_capture_user_set": True,
        }))
        self.assertFalse(dictation_debug_enabled_from_settings({
            "dictation_debug_capture": False,
            "dictation_debug_capture_user_set": True,
        }))

    def test_default_debug_root_uses_caches_not_documents(self):
        from app_paths import dictation_debug_dir

        self.assertEqual(default_dictation_debug_root(), dictation_debug_dir())
        self.assertNotIn("/Documents/", str(default_dictation_debug_root()))

    def test_default_retention_keeps_more_quality_samples(self):
        self.assertGreaterEqual(DICTATION_DEBUG_MAX_ENTRIES, 30)

    def test_audio_quality_metrics_include_level_and_activity(self):
        t = np.arange(16000, dtype=np.float32) / 16000.0
        audio = np.concatenate([
            np.zeros(16000, dtype=np.float32),
            np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32) * 0.02,
        ])

        metrics = dictation_audio_quality_metrics(audio, sample_rate=16000)

        self.assertGreater(metrics["audio_rms"], 0.0)
        self.assertAlmostEqual(metrics["audio_peak"], 0.02, places=5)
        self.assertGreater(metrics["speech_activity_seconds"], 0.0)
        self.assertGreater(metrics["speech_activity_ratio"], 0.0)
        self.assertEqual(metrics["audio_duration_seconds"], 2.0)


if __name__ == "__main__":
    unittest.main()
