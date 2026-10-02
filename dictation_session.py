"""Own a dictation session across capture, asynchronous ASR, and paste."""

from dataclasses import dataclass
import threading


@dataclass(frozen=True)
class DictationSessionToken:
    generation: int


class DictationSessionController:
    def __init__(self):
        self._lock = threading.RLock()
        self._generation = 0
        self._token = None
        self._state = "idle"

    @property
    def current(self):
        with self._lock:
            return self._token

    @property
    def state(self):
        with self._lock:
            return self._state

    def is_current(self, token):
        with self._lock:
            return token is not None and token == self._token

    def start_capture(self):
        with self._lock:
            if self._state not in {"idle", "done"}:
                return None
            self._generation += 1
            self._token = DictationSessionToken(self._generation)
            self._state = "recording"
            return self._token

    def begin_processing(self, token):
        with self._lock:
            if not self.is_current(token) or self._state != "recording":
                return False
            self._state = "processing"
            return True

    def run_if_current(self, token, callback):
        with self._lock:
            if not self.is_current(token) or self._state != "processing":
                return False
            callback()
            return True

    def finish_processing(self, token, *, done, callback):
        with self._lock:
            if not self.is_current(token) or self._state != "processing":
                return False
            self._state = "done" if done else "idle"
            callback()
            return True

    def complete_done(self, token, callback):
        with self._lock:
            if not self.is_current(token) or self._state != "done":
                return False
            self._state = "idle"
            callback()
            return True

    def cancel(self, token, callback=None):
        with self._lock:
            if not self.is_current(token):
                return False
            self.invalidate()
            if callback is not None:
                callback()
            return True

    def invalidate(self, *, state="idle"):
        with self._lock:
            self._generation += 1
            self._token = None
            self._state = state
