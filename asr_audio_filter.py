"""Compatibility shim for shared ASR audio/result filtering helpers."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path


def _default_common_root():
    app_root = Path(__file__).resolve().parent
    if (app_root / "lwhis_common" / "asr_audio_filter.py").is_file():
        return app_root
    return app_root.parent / "lwhis"


_CONFIGURED_ROOT = os.environ.get("LWHIS_COMMON_ROOT")
_COMMON_ROOT = Path(_CONFIGURED_ROOT or _default_common_root()).expanduser().resolve()
_ADDED_COMMON_PATH = False
if (_COMMON_ROOT / "lwhis_common" / "asr_audio_filter.py").is_file():
    if str(_COMMON_ROOT) not in sys.path:
        sys.path.insert(0, str(_COMMON_ROOT))
        _ADDED_COMMON_PATH = True
elif _CONFIGURED_ROOT:
    raise ModuleNotFoundError(
        f"LWHIS_COMMON_ROOT does not contain lwhis_common: {_COMMON_ROOT}"
    )

try:
    _MODULE = importlib.import_module("lwhis_common.asr_audio_filter")
except ModuleNotFoundError as exc:
    if exc.name not in {"lwhis_common", "lwhis_common.asr_audio_filter"}:
        raise
    raise ModuleNotFoundError(
        "Cannot import lwhis_common.asr_audio_filter. Install lwhis-common from "
        "the Dictation/ASR server repo, keep that source repo beside Live, or "
        "set LWHIS_COMMON_ROOT to its directory."
    ) from exc
finally:
    # Keep product-private modules in Live from being shadowed by Dictation.
    if _ADDED_COMMON_PATH:
        sys.path.remove(str(_COMMON_ROOT))

__all__ = tuple(getattr(_MODULE, "__all__", ()))
globals().update({name: getattr(_MODULE, name) for name in __all__})
