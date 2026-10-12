"""Application mode configuration for Dictation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


APP_MODE_DICTATION = "dictation"

_STATUS_TITLES = {
    "starting": "◌",
    "loading": "◌",
    "idle": "🎙",
    "recording": "🎙",
    "processing": "✍️",
    "done": "✅",
    "error": "!",
    "restarting": "🔄",
}


@dataclass(frozen=True)
class AppModeConfig:
    mode: str
    app_name: str
    lock_files: tuple[Path, ...]


def app_mode_config(mode=APP_MODE_DICTATION, *, app_dir=None):
    if mode != APP_MODE_DICTATION:
        raise ValueError(f"Unsupported Dictation mode: {mode}")
    app_dir = Path(app_dir or Path(__file__).parent)
    return AppModeConfig(
        mode=mode,
        app_name="LWhis Dictation",
        lock_files=(app_dir / ".lwhis-dictation.lock",),
    )


def status_title_for_app_mode(mode, state):
    if mode != APP_MODE_DICTATION:
        raise ValueError(f"Unsupported Dictation mode: {mode}")
    return _STATUS_TITLES.get(state, _STATUS_TITLES["starting"])
