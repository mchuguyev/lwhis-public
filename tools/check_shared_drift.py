#!/usr/bin/env python3
"""Check that vendored shared files have not drifted between sibling repos."""

from __future__ import annotations

import argparse
import filecmp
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
    "input_devices.py",
    "live_decode.py",
    "live_models.py",
    "main_thread_callbacks.py",
    "menu_design.py",
    "whisper_backend.py",
    "window_state.py",
]


def default_sibling_root(root: Path) -> Path:
    if root.name == "lwhis":
        return root.parent / "lwhis-live"
    if root.name == "lwhis-live":
        return root.parent / "lwhis"
    return root.parent / "lwhis-live"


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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check shared-file drift between lwhis sibling repositories.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--sibling", type=Path)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    sibling = (args.sibling or default_sibling_root(root)).resolve()
    problems = check_shared_files(root, sibling)
    if problems:
        for problem in problems:
            print(problem)
        return 1
    print("Shared files are in sync.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
