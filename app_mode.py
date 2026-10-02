"""Application mode configuration for the Dictation/Live split migration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


APP_MODE_MONOLITH = "monolith"
APP_MODE_DICTATION = "dictation"
APP_MODE_LIVE = "live"

_DEFAULT_STATUS_TITLES = {
    "starting": "◌",
    "loading": "◌",
    "idle": "🎙",
    "recording": "🎙",
    "processing": "🔄",
    "done": "✅",
    "error": "!",
    "restarting": "🔄",
}

_DICTATION_STATUS_TITLES = {
    **_DEFAULT_STATUS_TITLES,
    "processing": "✍️",
}

_LIVE_STATUS_TITLES = {
    "starting": "📝",
    "loading": "📝",
    "idle": "📝",
    "recording": "📝",
    "processing": "📝",
    "done": "📝",
}


@dataclass(frozen=True)
class AppModeConfig:
    mode: str
    app_name: str
    enable_dictation: bool
    enable_live: bool
    lock_files: tuple[Path, ...]


def app_mode_config(mode=APP_MODE_MONOLITH, *, app_dir=None):
    app_dir = Path(app_dir or Path(__file__).parent)
    legacy_lock = app_dir / ".lwhis.lock"
    dictation_lock = app_dir / ".lwhis-dictation.lock"
    live_lock = app_dir / ".lwhis-live.lock"

    if mode == APP_MODE_DICTATION:
        return AppModeConfig(
            mode=mode,
            app_name="LWhis Dictation",
            enable_dictation=True,
            enable_live=False,
            lock_files=(dictation_lock,),
        )
    if mode == APP_MODE_LIVE:
        return AppModeConfig(
            mode=mode,
            app_name="LWhis Live",
            enable_dictation=False,
            enable_live=True,
            lock_files=(live_lock,),
        )
    return AppModeConfig(
        mode=APP_MODE_MONOLITH,
        app_name="LWhis",
        enable_dictation=True,
        enable_live=True,
        lock_files=(legacy_lock, dictation_lock, live_lock),
    )


def status_title_for_app_mode(mode, state):
    if mode == APP_MODE_LIVE:
        titles = _LIVE_STATUS_TITLES
    elif mode == APP_MODE_DICTATION:
        titles = _DICTATION_STATUS_TITLES
    else:
        titles = _DEFAULT_STATUS_TITLES
    return titles.get(state, _DEFAULT_STATUS_TITLES["starting"])
