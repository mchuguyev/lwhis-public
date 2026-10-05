#!/usr/bin/env python3
"""Refuse bundle/environment replacement while either product or ASR is running."""

import re
import subprocess
import sys


NATIVE_PROCESS = re.compile(r"/Contents/MacOS/LWhis (?:Dictation|Live|ASR Server|ASR Tracker)(?:\s|$)")
PYTHON_ENTRYPOINT = re.compile(r"(?:^|\s)(?:\S*/)?(?:app_dictation|app_live|asr_server|dictation_capture_worker)\.py(?:\s|$)")


def running_lwhis_processes(snapshot):
    running = []
    for line in snapshot.splitlines():
        fields = line.strip().split(None, 1)
        if len(fields) == 2 and fields[0].isdigit():
            if NATIVE_PROCESS.search(fields[1]) or PYTHON_ENTRYPOINT.search(fields[1]):
                running.append((int(fields[0]), fields[1]))
    return running


def main():
    try:
        result = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True,
                                text=True, check=True, timeout=5)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"Cannot verify update safety: {exc}", file=sys.stderr)
        return 1
    running = running_lwhis_processes(result.stdout)
    if running:
        print("Update blocked: quit Dictation and Live, let ASR finish, then stop ASR before updating.", file=sys.stderr)
        for pid, command in running:
            print(f"  {pid}: {command}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
