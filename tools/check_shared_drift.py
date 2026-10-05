#!/usr/bin/env python3
"""Check that vendored shared files have not drifted between sibling repos."""

from __future__ import annotations

import argparse
import filecmp
import os
from pathlib import Path


DEFAULT_SHARED_FILES = [
    "asr.py",
    "asr_audio_filter.py",
    "asr_client.py",
    "asr_models.py",
    "asr_server_process.py",
    "asr_transport.py",
    "audio_capture.py",
    "audio_feedback.py",
    "audio_mix.py",
    "appkit_ui.py",
    "common_package.py",
    "input_devices.py",
    "live_decode.py",
    "live_models.py",
    "main_thread_callbacks.py",
    "requirements-constraints.txt",
    "whisper_backend.py",
    "window_state.py",
    "vendor/mlx_whisper_beam/transcribe.py",
    "vendor/mlx_whisper_beam/timing.py",
]

DEFAULT_COMMON_FILES = [
    "lwhis_common/asr_audio_filter.py",
    "lwhis_common/whisper_alignment.py",
    "lwhis_common/runtime_identity.py",
]


def default_sibling_root(root: Path) -> Path:
    if (root / "lwhis_common").is_dir() or (root / "asr_server.py").is_file():
        return root.parent / "lwhis-live"
    return root.parent / "lwhis"


def default_common_root(root: Path) -> Path:
    if (root / "lwhis_common").is_dir():
        return root
    return root.parent / "lwhis"


def resolve_common_root(root: Path, common: Path | None = None) -> Path:
    if common is not None:
        return common
    configured = os.environ.get("LWHIS_COMMON_ROOT")
    if configured:
        return Path(configured)
    return default_common_root(root)


def check_shared_files(root: Path, sibling: Path, files=DEFAULT_SHARED_FILES):
    problems = []
    for relative_name in files:
        left = root / relative_name
        right = sibling / relative_name
        if not left.exists():
            problems.append(f"missing in current repo: {relative_name}")
            continue
        if not right.exists():
            problems.append(f"missing in sibling: {relative_name}")
            continue
        if not filecmp.cmp(left, right, shallow=False):
            problems.append(f"changed: {relative_name}")
    return problems


def check_common_files(common: Path, files=DEFAULT_COMMON_FILES):
    problems = []
    for relative_name in files:
        path = common / relative_name
        if not path.exists():
            problems.append(f"missing in common package: {relative_name}")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check shared-file drift between lwhis sibling repositories.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--sibling", type=Path)
    parser.add_argument("--common", type=Path)
    parser.add_argument("--allow-missing-sibling", action="store_true",
                        help="Skip sibling comparison for a standalone source checkout")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    sibling = (args.sibling or default_sibling_root(root)).resolve()
    common = resolve_common_root(root, args.common).resolve()
    standalone = args.allow_missing_sibling and not sibling.exists() and args.sibling is None
    problems = [] if standalone else check_shared_files(root, sibling)
    problems.extend(check_common_files(common))
    if problems:
        for problem in problems:
            print(problem)
        return 1
    print("Shared package is present; sibling comparison skipped (standalone checkout)."
          if standalone else "Shared files are in sync.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
