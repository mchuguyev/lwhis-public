"""One atomic, asynchronously replaced audio/text record for dictation recovery."""

import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import wave
import zipfile
import numpy as np

from app_paths import dictation_settings_dir
from audio_capture import downmix_to_mono, float32_to_int16_pcm


class LastDictationStore:
    def __init__(self, *, root=None, log=None, on_error=None):
        self.root = Path(root) if root is not None else dictation_settings_dir() / "Last Dictation"
        self.path = self.root / "last_dictation.zip"
        self._log = log
        self._on_error = on_error
        self._condition = threading.Condition()
        self._pending = None
        self._writing = False
        self._generation = 0
        self._closed = False
        self._worker = None

    def load_text(self):
        try:
            with zipfile.ZipFile(self.path) as archive:
                if archive.getinfo("metadata.json").file_size > 4 * 1024 * 1024:
                    raise ValueError("Last Dictation metadata is too large")
                archive.getinfo("audio.wav")
                metadata = json.loads(archive.read("metadata.json"))
            if metadata.get("version") != 1 or not isinstance(metadata.get("text"), str):
                raise ValueError("Invalid Last Dictation metadata")
            return metadata["text"]
        except FileNotFoundError:
            return ""
        except (OSError, ValueError, KeyError, TypeError, AttributeError, zipfile.BadZipFile) as exc:
            self._note(f"[dictation] Last Dictation could not be read: {exc}")
            return ""

    def load_audio(self):
        with zipfile.ZipFile(self.path) as archive:
            if archive.getinfo("metadata.json").file_size > 4 * 1024 * 1024:
                raise ValueError("Last Dictation metadata is too large")
            if archive.getinfo("audio.wav").file_size > 128 * 1024 * 1024:
                raise ValueError("Last Dictation audio is too large")
            metadata = json.loads(archive.read("metadata.json"))
            if not isinstance(metadata, dict) or metadata.get("version") != 1:
                raise ValueError("Invalid Last Dictation metadata")
            audio_bytes = archive.read("audio.wav")
        with wave.open(io.BytesIO(audio_bytes), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
                raise ValueError("Saved audio must be uncompressed mono PCM16")
            sample_rate = wav.getframerate()
            frames = wav.readframes(wav.getnframes())
            if not frames or len(frames) != wav.getnframes() * 2:
                raise ValueError("Saved audio is empty or incomplete")
        return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32767.0, sample_rate, metadata

    def save_async(self, *, audio, sample_rate, text, metadata=None):
        with self._condition:
            if self._closed:
                raise RuntimeError("Last Dictation store is closed")
            self._generation += 1
            self._pending = (self._generation, audio, sample_rate, {
                **(metadata or {}), "version": 1, "text": str(text),
                "created_at": time.time(), "sample_rate": int(sample_rate),
            })
            if self._worker is None:
                self._worker = threading.Thread(target=self._run, name="lwhis-last-dictation", daemon=True)
                self._worker.start()
            self._condition.notify_all()

    def flush(self, timeout_seconds=3.0):
        with self._condition:
            return self._condition.wait_for(
                lambda: self._pending is None and not self._writing,
                timeout=max(0.0, float(timeout_seconds)),
            )

    def close(self, timeout_seconds=3.0):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
            worker = self._worker
        if worker is not None:
            worker.join(timeout=max(0.0, float(timeout_seconds)))
        return worker is None or not worker.is_alive()

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending is not None or self._closed)
                if self._pending is None:
                    return
                record = self._pending
                self._pending = None
                self._writing = True
            try:
                self._write(*record)
            except Exception as exc:
                self._note(f"[dictation] Last Dictation save failed: {exc}")
                if self._on_error is not None:
                    try:
                        self._on_error(str(exc))
                    except Exception:
                        pass
            finally:
                with self._condition:
                    self._writing = False
                    self._condition.notify_all()

    def _write(self, generation, audio, sample_rate, metadata):
        audio_bytes = io.BytesIO()
        with wave.open(audio_bytes, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(int(sample_rate))
            wav.writeframes(float32_to_int16_pcm(downmix_to_mono(audio)).tobytes())
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.root, prefix=".last-dictation-", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                with zipfile.ZipFile(handle, "w", compression=zipfile.ZIP_STORED) as archive:
                    archive.writestr("audio.wav", audio_bytes.getvalue())
                    archive.writestr("metadata.json", json.dumps(metadata, ensure_ascii=False))
                handle.flush()
                os.fsync(handle.fileno())
            # A newer pending record supersedes an in-flight write before publication.
            with self._condition:
                if generation == self._generation:
                    temporary.replace(self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _note(self, message):
        if self._log is not None:
            self._log(message)
