import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
import wave
import zipfile

import numpy as np

from last_dictation import LastDictationStore


class LastDictationStoreTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.errors = Mock()
        self.store = LastDictationStore(root=self.root, on_error=self.errors)
        self.addCleanup(self.store.close)
        self.audio = np.array([0.0, 0.25, -0.5, 1.0], dtype=np.float32)

    def save(self, text):
        self.store.save_async(audio=self.audio, sample_rate=16000, text=text)

    def test_empty_store_has_no_text(self):
        self.assertEqual(self.store.load_text(), "")
        self.assertFalse(self.store.path.exists())

    def test_audio_and_text_survive_a_new_store_instance(self):
        self.save("Saved words.")
        self.assertTrue(self.store.flush())
        self.assertTrue(self.store.close())
        self.assertEqual(LastDictationStore(root=self.root).load_text(), "Saved words.")
        with zipfile.ZipFile(self.store.path) as archive:
            self.assertEqual(set(archive.namelist()), {"audio.wav", "metadata.json"})
            metadata = json.loads(archive.read("metadata.json"))
            self.assertEqual(metadata["version"], 1)
            self.assertEqual(metadata["sample_rate"], 16000)
            with wave.open(io.BytesIO(archive.read("audio.wav"))) as wav:
                self.assertEqual(wav.getnchannels(), 1)
                self.assertEqual(wav.getsampwidth(), 2)
                self.assertEqual(wav.getframerate(), 16000)
                self.assertEqual(wav.getnframes(), len(self.audio))
        self.assertEqual(self.store.path.stat().st_mode & 0o777, 0o600)
        self.errors.assert_not_called()

    def test_saved_audio_can_be_retried_after_restart_without_modifying_archive(self):
        self.store.save_async(audio=self.audio, sample_rate=16000, text="",
                              metadata={"language_mode": "english_russian"})
        self.assertTrue(self.store.flush())
        before = self.store.path.read_bytes()
        audio, rate, metadata = LastDictationStore(root=self.root).load_audio()
        np.testing.assert_allclose(audio, self.audio, atol=1 / 32767)
        self.assertEqual(rate, 16000)
        self.assertEqual(metadata["language_mode"], "english_russian")
        self.assertEqual(self.store.path.read_bytes(), before)

    def test_invalid_or_empty_saved_audio_cannot_be_retried(self):
        for contents in (b"not a wav", b""):
            with zipfile.ZipFile(self.store.path, "w") as archive:
                archive.writestr("metadata.json", json.dumps({"version": 1, "text": ""}))
                archive.writestr("audio.wav", contents)
            with self.assertRaises((ValueError, wave.Error, EOFError)):
                self.store.load_audio()

    def test_multiple_dictations_replace_one_record_without_history(self):
        for text in ("First", "Second", "Third"):
            self.save(text)
            self.assertTrue(self.store.flush())
            self.assertEqual(self.store.load_text(), text)
            self.assertEqual(list(self.root.iterdir()), [self.store.path])

    def test_save_does_not_wait_for_disk_and_only_latest_pending_record_wins(self):
        entered, release = threading.Event(), threading.Event()
        original_write = self.store._write
        written = []

        def write(*record):
            written.append(record[-1]["text"])
            if len(written) == 1:
                entered.set()
                release.wait(3)
            original_write(*record)

        with patch.object(self.store, "_write", side_effect=write):
            self.save("First")
            try:
                self.assertTrue(entered.wait(1))
                self.assertFalse(self.store.flush(timeout_seconds=0))
                self.save("Second")
                self.save("Third")
                self.assertFalse(self.store.path.exists())
            finally:
                release.set()
            self.assertTrue(self.store.flush())
        self.assertEqual(written, ["First", "Third"])
        self.assertEqual(self.store.load_text(), "Third")

    def test_failed_replace_preserves_previous_record_and_removes_temporary_file(self):
        self.save("Previous")
        self.assertTrue(self.store.flush())
        with patch.object(Path, "replace", side_effect=OSError("disk unavailable")):
            self.save("New")
            self.assertTrue(self.store.flush())
        self.assertEqual(self.store.load_text(), "Previous")
        self.assertEqual(list(self.root.iterdir()), [self.store.path])
        self.errors.assert_called_once_with("disk unavailable")
        self.save("Recovered")
        self.assertTrue(self.store.flush())
        self.assertEqual(self.store.load_text(), "Recovered")

    def test_corrupt_archive_and_invalid_metadata_are_ignored(self):
        self.store.path.write_bytes(b"not a zip archive")
        self.assertEqual(self.store.load_text(), "")
        for metadata in ([], {"version": 2, "text": "Old"}, {"version": 1, "text": None}):
            with self.subTest(metadata=metadata):
                with zipfile.ZipFile(self.store.path, "w") as archive:
                    archive.writestr("audio.wav", b"")
                    archive.writestr("metadata.json", json.dumps(metadata))
                self.assertEqual(self.store.load_text(), "")

    def test_empty_transcript_replaces_previous_text_but_preserves_latest_audio(self):
        self.save("Previous")
        self.assertTrue(self.store.flush())
        self.save("")
        self.assertTrue(self.store.flush())
        self.assertEqual(self.store.load_text(), "")
        with zipfile.ZipFile(self.store.path) as archive:
            self.assertGreater(len(archive.read("audio.wav")), 44)

    def test_close_flushes_pending_save_and_rejects_later_writes(self):
        self.save("Final")
        self.assertTrue(self.store.close())
        self.assertEqual(self.store.load_text(), "Final")
        with self.assertRaises(RuntimeError):
            self.save("Too late")


if __name__ == "__main__":
    unittest.main()
