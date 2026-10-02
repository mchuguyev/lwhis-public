"""Small helpers for combining live audio streams."""

import numpy as np

from audio_capture import downmix_to_mono


def mix_mono_audio(primary, secondary):
    """Sum two mono-ish float streams, padding the shorter one with silence."""
    left = downmix_to_mono(primary)
    right = downmix_to_mono(secondary)
    length = max(len(left), len(right))
    if length == 0:
        return np.array([], dtype=np.float32)
    mixed = np.zeros(length, dtype=np.float32)
    if len(left):
        mixed[: len(left)] += left.astype(np.float32, copy=False)
    if len(right):
        mixed[: len(right)] += right.astype(np.float32, copy=False)
    return np.clip(mixed, -1.0, 1.0).astype(np.float32, copy=False)


class MonoAudioBuffer:
    """FIFO buffer for aligning an optional secondary audio stream."""

    def __init__(self):
        self._chunks = []
        self._offset = 0
        self._samples = 0

    @property
    def samples(self):
        return self._samples

    def extend(self, audio):
        mono = downmix_to_mono(audio)
        if len(mono) == 0:
            return
        self._chunks.append(mono.astype(np.float32, copy=False))
        self._samples += len(mono)

    def take(self, count):
        audio, _available_before, _filled = self.take_with_stats(count)
        return audio

    def take_with_stats(self, count):
        count = max(0, int(count or 0))
        if count == 0:
            return np.array([], dtype=np.float32), self._samples, 0
        available_before = self._samples
        out = np.zeros(count, dtype=np.float32)
        written = 0
        while written < count and self._chunks:
            chunk = self._chunks[0]
            available = len(chunk) - self._offset
            if available <= 0:
                self._chunks.pop(0)
                self._offset = 0
                continue
            n = min(count - written, available)
            out[written: written + n] = chunk[self._offset: self._offset + n]
            written += n
            self._offset += n
            self._samples -= n
            if self._offset >= len(chunk):
                self._chunks.pop(0)
                self._offset = 0
        return out, available_before, written
