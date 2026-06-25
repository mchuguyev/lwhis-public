import numpy as np


def downmix_to_mono(audio):
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2 and arr.shape[1] == 1:
        return arr[:, 0]
    if arr.ndim == 2:
        return arr.mean(axis=1).astype(np.float32)
    return arr.reshape(-1).astype(np.float32)


def float32_to_int16_pcm(audio):
    mono = downmix_to_mono(audio)
    clipped = np.clip(mono, -1.0, 1.0)
    return (clipped * 32767).astype(np.int16)


def preferred_input_channels(device):
    max_channels = int(device.get("max_input_channels", 1) or 1)
    return max(1, min(2, max_channels))


def is_blackhole_device_name(name):
    return "blackhole" in (name or "").lower()
