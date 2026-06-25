"""Domain lock helpers for Dictation/Live split migration."""

from __future__ import annotations

import fcntl
from pathlib import Path


class AppLockError(RuntimeError):
    pass


class AppLockSet:
    def __init__(self, files):
        self._files = list(files)

    def release(self):
        while self._files:
            handle = self._files.pop()
            try:
                fcntl.flock(handle, fcntl.LOCK_UN)
            finally:
                handle.close()


def acquire_lock_files(paths):
    handles = []
    try:
        for path in paths:
            lock_path = Path(path)
            handle = open(lock_path, "w")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                handle.close()
                raise AppLockError(str(lock_path)) from exc
            handles.append(handle)
    except Exception:
        AppLockSet(handles).release()
        raise
    return AppLockSet(handles)
