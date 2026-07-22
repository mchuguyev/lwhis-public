"""Compatibility shim for shared ASR audio/result filtering helpers."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path


def _default_common_root():
    app_root = Path(__file__).resolve().parent
    if app_root.name == "lwhis":
        return app_root
    return app_root.parent / "lwhis"


_COMMON_ROOT = Path(os.environ.get("LWHIS_COMMON_ROOT") or _default_common_root())
_IMPL_PATH = _COMMON_ROOT / "lwhis_common" / "asr_audio_filter.py"

if not _IMPL_PATH.exists():
    raise ModuleNotFoundError(
        "Cannot import lwhis_common.asr_audio_filter. Place lwhis_common in "
        "the Dictation/ASR server repo or set LWHIS_COMMON_ROOT to a directory "
        "containing lwhis_common."
    )

_SPEC = importlib.util.spec_from_file_location(
    "_lwhis_common_asr_audio_filter",
    _IMPL_PATH,
)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Cannot load shared ASR filter from {_IMPL_PATH}")

_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

__all__ = tuple(getattr(_MODULE, "__all__", ()))
globals().update({name: getattr(_MODULE, name) for name in __all__})
