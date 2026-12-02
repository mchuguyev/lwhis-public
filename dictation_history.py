"""Bounded local text history; disk writes never run on the paste path."""

from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
import uuid

from app_paths import dictation_settings_dir


DICTATION_HISTORY_LIMIT = 10
_MAX_FILE_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class DictationHistoryEntry:
    id: str
    created_at: float
    text: str


def history_item_title(entry, position):
    preview = " ".join(entry.text.split())
    if len(preview) > 60:
        preview = preview[:59].rstrip() + "…"
    stamp = datetime.fromtimestamp(entry.created_at).strftime("%d %b %H:%M")
    return f"{position}. {stamp}  {preview}"


class DictationHistoryStore:
    def __init__(self, *, root=None, log=None, on_error=None):
        self.root = Path(root) if root is not None else dictation_settings_dir() / "Last Dictation"
        self.path = self.root / "history.json"
        self._log = log
        self._on_error = on_error
        self._condition = threading.Condition()
        self._pending = None
        self._writing = False
        self._closed = False
        self._worker = None
        self._entries = self._load()

    def _load(self):
        try:
            if self.path.stat().st_size > _MAX_FILE_BYTES:
                raise ValueError("Dictation history is too large")
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if payload.get("version") != 1 or not isinstance(payload.get("entries"), list):
                raise ValueError("Invalid dictation history")
            entries = []
            ids = set()
            for row in payload["entries"][-DICTATION_HISTORY_LIMIT:]:
                entry = DictationHistoryEntry(**row)
                if (not isinstance(entry.text, str) or not entry.text.strip()
                        or not isinstance(entry.id, str) or not entry.id or entry.id in ids
                        or not math.isfinite(entry.created_at)):
                    raise ValueError("Invalid dictation history entry")
                datetime.fromtimestamp(entry.created_at)
                ids.add(entry.id)
                entries.append(entry)
            return tuple(entries)
        except FileNotFoundError:
            return ()
        except (OSError, ValueError, TypeError, AttributeError, OverflowError) as exc:
            self._report_error(f"Could not read dictation history: {exc}")
            return ()

    def snapshot(self):
        """Immutable newest-first entries; no file reads when the menu refreshes."""
        with self._condition:
            return tuple(reversed(self._entries))

    def append(self, text, *, created_at=None):
        if not isinstance(text, str) or not text.strip():
            return
        stamp = time.time() if created_at is None else float(created_at)
        if not math.isfinite(stamp):
            raise ValueError("Invalid dictation history timestamp")
        datetime.fromtimestamp(stamp)
        entry = DictationHistoryEntry(uuid.uuid4().hex, stamp, text)
        with self._condition:
            if self._closed:
                raise RuntimeError("Dictation history is closed")
            self._entries = (*self._entries, entry)[-DICTATION_HISTORY_LIMIT:]
            # Coalescing saves is safe: each pending snapshot contains all ten
            # entries, including dictations added while a previous save runs.
            self._pending = self._entries
            if self._worker is None:
                self._worker = threading.Thread(target=self._run, name="lwhis-dictation-history", daemon=True)
                self._worker.start()
            self._condition.notify_all()

    def seed_existing(self, last_text=""):
        """Import accepted legacy text once, at startup, without touching audio."""
        if self.path.exists() or self.snapshot():
            return
        records = []
        for folder in sorted((self.root / "Recent Recordings").glob("*"))[-DICTATION_HISTORY_LIMIT:]:
            path = folder / "metadata.json"
            try:
                if path.stat().st_size > _MAX_FILE_BYTES:
                    continue
                metadata = json.loads(path.read_text(encoding="utf-8"))
                phase = metadata.get("fallback") or metadata.get("primary") or {}
                text = phase.get("clean_text")
                if phase.get("accepted") is not True or not isinstance(text, str) or not text.strip():
                    continue
                stamp = datetime.fromisoformat(metadata["created_at"]).timestamp()
                if math.isfinite(stamp):
                    records.append((stamp, text))
            except (OSError, KeyError, ValueError, TypeError, AttributeError, OverflowError):
                continue
        for stamp, text in sorted(records):
            self.append(text, created_at=stamp)
        if last_text and (not records or sorted(records)[-1][1] != last_text):
            self.append(last_text)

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
                entries, self._pending = self._pending, None
                self._writing = True
            try:
                self._write(entries)
            except Exception as exc:
                self._report_error(str(exc))
            finally:
                with self._condition:
                    self._writing = False
                    self._condition.notify_all()

    def _write(self, entries):
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.root,
                                             prefix=".history-", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                json.dump({"version": 1, "entries": [asdict(entry) for entry in entries]},
                          handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _report_error(self, detail):
        if self._log is not None:
            self._log(f"[dictation] history unavailable: {detail}")
        if self._on_error is not None:
            try:
                self._on_error(detail)
            except Exception:
                pass
