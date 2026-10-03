"""Load canonical shared modules without shadowing product-private imports."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path


def load_common_module(name):
    app_root = Path(__file__).resolve().parent
    default_root = app_root if (app_root / "lwhis_common").is_dir() else app_root.parent / "lwhis"
    configured_root = os.environ.get("LWHIS_COMMON_ROOT")
    common_root = Path(configured_root or default_root).expanduser().resolve()
    added_path = False
    if (common_root / "lwhis_common" / "__init__.py").is_file():
        if str(common_root) not in sys.path:
            sys.path.insert(0, str(common_root))
            added_path = True
    elif configured_root:
        raise ModuleNotFoundError(
            f"LWHIS_COMMON_ROOT does not contain lwhis_common: {common_root}"
        )

    module_name = f"lwhis_common.{name}"
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name not in {"lwhis_common", module_name}:
            raise
        raise ModuleNotFoundError(
            f"Cannot import {module_name}. Install lwhis-common from "
            "the Dictation/ASR server repo, keep that source repo beside Live, or "
            "set LWHIS_COMMON_ROOT to its directory."
        ) from exc
    finally:
        if added_path:
            sys.path.remove(str(common_root))
