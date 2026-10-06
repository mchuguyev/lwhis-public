import json
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dictation_debug import (
    DICTATION_DEBUG_MAX_ENTRIES,
    DictationDebugStore,
    RecentDictationStore,
    default_dictation_debug_root,
    default_recent_dictation_root,
    dictation_audio_quality_metrics,
    dictation_debug_enabled_from_settings,
    dictation_rejection_reason,
    json_safe,
)
from dictation_quality import dictation_result_keep_decision, prepare_dictation_audio_for_asr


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

    def test_recent_recordings_live_beside_last_dictation(self):
        self.assertEqual(default_recent_dictation_root().parent.name, "Last Dictation")

    def test_recent_store_keeps_five_complete_recordings_across_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Recent Recordings"
            store = RecentDictationStore(root=root)
            audio = np.array([0.0, 0.25, -0.5], dtype=np.float32)
            for index in range(6):
                store.save_async(
                    audio=audio, sample_rate=16000,
                    metadata={"index": index, "primary": {"rejection_reason": "empty_transcript"}},
                )
                self.assertTrue(store.flush())
            self.assertTrue(store.close())
            folders = sorted(path for path in root.iterdir() if path.is_dir())
            self.assertEqual(len(folders), 5)
            payloads = [json.loads((path / "metadata.json").read_text()) for path in folders]
            self.assertEqual([payload["index"] for payload in payloads], list(range(1, 6)))
            self.assertTrue(all(payload["primary"]["rejection_reason"] == "empty_transcript" for payload in payloads))
            self.assertEqual(root.stat().st_mode & 0o777, 0o700)
            self.assertEqual(folders[-1].stat().st_mode & 0o777, 0o700)
            self.assertEqual((folders[-1] / "audio.wav").stat().st_mode & 0o777, 0o600)
            self.assertEqual((folders[-1] / "metadata.json").stat().st_mode & 0o777, 0o600)
            with wave.open(str(folders[-1] / "audio.wav"), "rb") as wav:
                self.assertEqual(wav.getnframes(), len(audio))
            reopened = RecentDictationStore(root=root)
            self.assertTrue(reopened.close())
            self.assertEqual(len(list(root.glob("*/metadata.json"))), 5)

    def test_recent_save_is_queued_without_waiting_for_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = RecentDictationStore(root=Path(tmp))
            entered, release = threading.Event(), threading.Event()
            original_save = store._store.save

            def slow_save(**kwargs):
                entered.set()
                release.wait(3)
                return original_save(**kwargs)

            with patch.object(store._store, "save", side_effect=slow_save):
                store.save_async(audio=np.zeros(160, dtype=np.float32), sample_rate=16000, metadata={})
                try:
                    self.assertTrue(entered.wait(1))
                    self.assertFalse(store.flush(timeout_seconds=0))
                    store.save_async(audio=np.zeros(160, dtype=np.float32), sample_rate=16000, metadata={})
                finally:
                    release.set()
                self.assertTrue(store.flush())
            self.assertTrue(store.close())

    def test_rejection_reason_identifies_short_speech_word_limit(self):
        sample_rate = 16000
        t = np.arange(sample_rate // 4, dtype=np.float32) / sample_rate
        captured = np.concatenate([
            (np.sin(2 * np.pi * 440 * t) * 0.04).astype(np.float32),
            np.zeros(sample_rate // 2, dtype=np.float32),
        ])
        prepared = prepare_dictation_audio_for_asr(captured, sample_rate=sample_rate)
        result = {"text": "One two three.", "language": "en"}
        self.assertTrue(prepared.should_transcribe)
        self.assertFalse(dictation_result_keep_decision(
            result, audio=prepared.audio, sample_rate=sample_rate,
            audio_preparation=prepared,
        ).keep)
        self.assertEqual(dictation_rejection_reason(
            result, text=result["text"], audio=prepared.audio, sample_rate=sample_rate,
            allowed_languages={"en"}, audio_preparation=prepared,
        ), "speech_activity_word_limit")

    def test_rejection_reason_distinguishes_empty_and_no_speech_metadata(self):
        sample_rate = 16000
        t = np.arange(sample_rate, dtype=np.float32) / sample_rate
        audio = (np.sin(2 * np.pi * 440 * t) * 0.04).astype(np.float32)
        prepared = prepare_dictation_audio_for_asr(audio, sample_rate=sample_rate)
        base = dict(text="", audio=prepared.audio, sample_rate=sample_rate,
                    allowed_languages={"en"}, audio_preparation=prepared)
        self.assertEqual(dictation_rejection_reason({}, **base), "empty_transcript")
        result = {"text": "Okay.", "language": "en", "segments": [{
            "text": "Okay.", "no_speech_prob": 0.9,
        }]}
        self.assertFalse(dictation_result_keep_decision(
            result, audio=prepared.audio, sample_rate=sample_rate,
            audio_preparation=prepared,
        ).keep)
        self.assertEqual(dictation_rejection_reason(
            result, text=result["text"], audio=prepared.audio, sample_rate=sample_rate,
            allowed_languages={"en"}, audio_preparation=prepared,
        ), "high_no_speech_probability")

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
