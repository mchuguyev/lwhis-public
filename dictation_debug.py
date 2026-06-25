"""Bounded debug capture for ordinary dictation quality investigations."""

import json
import shutil
import wave
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from audio_capture import downmix_to_mono, float32_to_int16_pcm
from app_paths import dictation_debug_dir
from asr_result_filter import audio_rms, speech_activity_seconds, speech_activity_ratio


DICTATION_DEBUG_SETTINGS_KEY = "dictation_debug_capture"
DICTATION_DEBUG_USER_SET_SETTINGS_KEY = "dictation_debug_capture_user_set"
DICTATION_DEBUG_MAX_ENTRIES = 30
DEFAULT_DICTATION_DEBUG_CAPTURE = False


def default_dictation_debug_root():
    return dictation_debug_dir()


def dictation_debug_enabled_from_settings(settings):
    settings = settings or {}
    if not bool(settings.get(DICTATION_DEBUG_USER_SET_SETTINGS_KEY, False)):
        return DEFAULT_DICTATION_DEBUG_CAPTURE
    return bool(settings.get(DICTATION_DEBUG_SETTINGS_KEY, DEFAULT_DICTATION_DEBUG_CAPTURE))


def dictation_audio_quality_metrics(audio, *, sample_rate):
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    active_seconds, total_seconds = speech_activity_seconds(arr, sample_rate=sample_rate)
    return {
        "audio_rms": audio_rms(arr),
        "audio_peak": peak,
        "speech_activity_seconds": active_seconds,
        "speech_activity_ratio": speech_activity_ratio(arr, sample_rate=sample_rate),
        "audio_duration_seconds": total_seconds,
    }


def timestamp_id(value):
    safe = str(value).split("+")[0]
    return safe.replace("T", "_").replace(":", "-")


def json_safe(value):
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    return value


class DictationDebugStore:
    def __init__(self, *, root=None, max_entries=DICTATION_DEBUG_MAX_ENTRIES, now=None):
        self.root = Path(root) if root is not None else default_dictation_debug_root()
        self.max_entries = max(1, int(max_entries))
        self.now = now or (lambda: datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"))

    def save(self, *, audio, sample_rate, metadata):
        created_at = self.now()
        folder = self._unique_folder(timestamp_id(created_at))
        folder.mkdir(parents=True, exist_ok=False)
        self._write_wav(folder / "audio.wav", audio, sample_rate=sample_rate)
        payload = {
            "created_at": created_at,
            "sample_rate": int(sample_rate),
            **json_safe(metadata or {}),
        }
        (folder / "metadata.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._prune()
        return folder

    def _unique_folder(self, base_name):
        folder = self.root / base_name
        if not folder.exists():
            return folder
        suffix = 2
        while True:
            candidate = self.root / f"{base_name}-{suffix}"
            if not candidate.exists():
                return candidate
            suffix += 1

    def _write_wav(self, path, audio, *, sample_rate):
        mono = downmix_to_mono(audio)
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(int(sample_rate))
            wav.writeframes(float32_to_int16_pcm(mono).tobytes())

    def _prune(self):
        if not self.root.exists():
            return
        entries = sorted(path for path in self.root.iterdir() if path.is_dir())
        for path in entries[:-self.max_entries]:
            shutil.rmtree(path, ignore_errors=True)
