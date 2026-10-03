"""Compatibility shim for shared ASR audio/result filtering helpers."""

from common_package import load_common_module


_MODULE = load_common_module("asr_audio_filter")

__all__ = tuple(getattr(_MODULE, "__all__", ()))
globals().update({name: getattr(_MODULE, name) for name in __all__})
