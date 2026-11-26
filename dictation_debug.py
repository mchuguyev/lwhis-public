"""Bounded debug capture for ordinary dictation quality investigations."""

import json
import os
import shutil
import tempfile
import threading
import wave
from collections import deque
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from audio_capture import downmix_to_mono, float32_to_int16_pcm
from app_paths import dictation_debug_dir, dictation_settings_dir
from asr_audio_filter import (
    ASR_AUDIO_PROFILE_DICTATION,
    MAX_ASR_COMPRESSION_RATIO,
    MAX_ASR_SEGMENT_END_OVERRUN_SECONDS,
    MAX_TRANSCRIPT_WORDS_PER_ACTIVE_SECOND,
    MAX_TRANSCRIPT_WORDS_PER_TOTAL_SECOND,
    NO_SPEECH_REJECT_THRESHOLD,
    REPEATED_TRANSCRIPT_TAIL_MIN_REPEATS,
    audio_rms,
    is_low_confidence_audio,
    result_after_segment_trim,
    should_keep_text,
    speech_activity_ratio,
    speech_activity_seconds,
    speech_activity_supports_transcript_text,
    trim_repeated_transcript_tail,
    transcript_word_count,
)


DICTATION_DEBUG_SETTINGS_KEY = "dictation_debug_capture"
DICTATION_DEBUG_USER_SET_SETTINGS_KEY = "dictation_debug_capture_user_set"
DICTATION_DEBUG_MAX_ENTRIES = 30
DEFAULT_DICTATION_DEBUG_CAPTURE = False
RECENT_DICTATION_DEBUG_MAX_ENTRIES = 5


def default_dictation_debug_root():
    return dictation_debug_dir()


def default_recent_dictation_root():
    return dictation_settings_dir() / "Last Dictation" / "Recent Recordings"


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


def dictation_rejection_reason(
    result, *, text, audio, sample_rate, allowed_languages,
    audio_preparation=None, transcript_cleanup=None,
):
    result = result_after_segment_trim(
        result, (transcript_cleanup or {}).get("trailing_segment"), text=text,
    )
    filtered = result_after_segment_trim(
        result, (transcript_cleanup or {}).get("segment_filter"), text=text,
    )
    clean = str(text or "").strip()
    if not should_keep_text(clean):
        return "empty_transcript"
    language = str(filtered.get("language") or "").strip().lower()
    language = {"english": "en", "russian": "ru"}.get(
        language, language.split("-")[0].split("_")[0],
    )
    if allowed_languages and language and language not in allowed_languages:
        return "unexpected_language"

    segments = [
        segment for segment in filtered.get("segments") or []
        if str(segment.get("text") or "").strip()
    ]
    for segment in segments:
        try:
            compression = float(segment.get("compression_ratio"))
        except (TypeError, ValueError):
            compression = None
        if compression is not None and compression >= MAX_ASR_COMPRESSION_RATIO:
            return "high_compression_ratio"
        try:
            end = float(segment.get("end"))
        except (TypeError, ValueError):
            end = None
        if (audio is not None and end is not None
                and end > len(audio) / sample_rate + MAX_ASR_SEGMENT_END_OVERRUN_SECONDS):
            return "segment_exceeds_audio"

    tail = trim_repeated_transcript_tail(clean)
    original_words = transcript_word_count(clean)
    removed_words = max(0, original_words - transcript_word_count(tail.text))
    if (
        tail.trimmed
        and tail.repeat_count >= REPEATED_TRANSCRIPT_TAIL_MIN_REPEATS
        and original_words >= 10
        and removed_words >= max(8, original_words // 2)
    ):
        return "repeated_transcript_tail"

    if audio is not None and not speech_activity_supports_transcript_text(
        clean, audio, sample_rate=sample_rate, profile=ASR_AUDIO_PROFILE_DICTATION,
        audio_preparation=audio_preparation,
    ):
        active = getattr(audio_preparation, "active_seconds", None)
        total = getattr(audio_preparation, "total_seconds", None)
        if active is None or total is None:
            active, total = speech_activity_seconds(audio, sample_rate=sample_rate)
        words = transcript_word_count(clean)
        if words > active * MAX_TRANSCRIPT_WORDS_PER_ACTIVE_SECOND:
            return "speech_activity_word_limit"
        if words > total * MAX_TRANSCRIPT_WORDS_PER_TOTAL_SECOND:
            return "audio_duration_word_limit"
        return "insufficient_speech_activity"

    if audio is not None and is_low_confidence_audio(audio):
        if not segments or any(segment.get("no_speech_prob") is None for segment in segments):
            return "low_confidence_audio"
    if segments:
        try:
            probabilities = [float(segment["no_speech_prob"]) for segment in segments]
        except (KeyError, TypeError, ValueError):
            probabilities = []
        if probabilities and all(probability >= NO_SPEECH_REJECT_THRESHOLD for probability in probabilities):
            return "high_no_speech_probability"
    return "other_result_filter"


class DictationDebugStore:
    def __init__(self, *, root=None, max_entries=DICTATION_DEBUG_MAX_ENTRIES, now=None):
        self.root = Path(root) if root is not None else default_dictation_debug_root()
        self.max_entries = max(1, int(max_entries))
        self.now = now or (lambda: datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"))

    def save(self, *, audio, sample_rate, metadata):
        created_at = self.now()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        folder = self._unique_folder(timestamp_id(created_at))
        temporary = Path(tempfile.mkdtemp(prefix=".dictation-", dir=self.root))
        try:
            self._write_wav(temporary / "audio.wav", audio, sample_rate=sample_rate)
            payload = {
                "created_at": created_at,
                "sample_rate": int(sample_rate),
                **json_safe(metadata or {}),
            }
            metadata_fd = os.open(
                temporary / "metadata.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600,
            )
            with os.fdopen(metadata_fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            temporary.rename(folder)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary, ignore_errors=True)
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
        audio_fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(audio_fd, "wb") as handle:
            with wave.open(handle, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(int(sample_rate))
                wav.writeframes(float32_to_int16_pcm(mono).tobytes())

    def _prune(self):
        if not self.root.exists():
            return
        entries = sorted(
            path for path in self.root.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )
        for path in entries[:-self.max_entries]:
            shutil.rmtree(path, ignore_errors=True)


class RecentDictationStore:
    def __init__(self, *, root=None, max_entries=RECENT_DICTATION_DEBUG_MAX_ENTRIES, log=None):
        self.path = Path(root) if root is not None else default_recent_dictation_root()
        self._store = DictationDebugStore(root=self.path, max_entries=max_entries)
        self._log = log
        self._condition = threading.Condition()
        self._pending = deque(maxlen=max(1, int(max_entries)))
        self._writing = False
        self._closed = False
        self._worker = None

    def save_async(self, *, audio, sample_rate, metadata):
        with self._condition:
            if self._closed:
                raise RuntimeError("Recent Dictations store is closed")
            self._pending.append((audio, sample_rate, metadata))
            if self._worker is None:
                self._worker = threading.Thread(target=self._run, name="lwhis-recent-dictations", daemon=True)
                self._worker.start()
            self._condition.notify_all()

    def flush(self, timeout_seconds=3.0):
        with self._condition:
            return self._condition.wait_for(
                lambda: not self._pending and not self._writing,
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
                self._condition.wait_for(lambda: self._pending or self._closed)
                if not self._pending:
                    return
                audio, sample_rate, metadata = self._pending.popleft()
                self._writing = True
            try:
                folder = self._store.save(audio=audio, sample_rate=sample_rate, metadata=metadata)
                if self._log is not None:
                    self._log(f"[dictation] recent diagnostic saved path={folder}")
            except Exception as exc:
                if self._log is not None:
                    self._log(f"[dictation] recent diagnostic save failed: {exc}")
            finally:
                with self._condition:
                    self._writing = False
                    self._condition.notify_all()
