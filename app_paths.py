"""macOS app-owned storage paths for LWhis Dictation."""

from __future__ import annotations

from pathlib import Path


DICTATION_APP_DATA_NAME = "LWhis Dictation"


def _home_path(home=None):
    return Path(home).expanduser() if home is not None else Path.home()


def user_library_dir(*, home=None):
    return _home_path(home) / "Library"


def dictation_settings_dir(*, home=None):
    return user_library_dir(home=home) / "Application Support" / DICTATION_APP_DATA_NAME


def dictation_logs_dir(*, home=None):
    return dictation_settings_dir(home=home) / "Logs"


def dictation_runtime_dir(*, home=None):
    return dictation_settings_dir(home=home) / "Runtime"


def dictation_cache_dir(*, home=None):
    return user_library_dir(home=home) / "Caches" / DICTATION_APP_DATA_NAME


def dictation_debug_dir(*, home=None):
    return dictation_cache_dir(home=home) / "Debug Dictations"
