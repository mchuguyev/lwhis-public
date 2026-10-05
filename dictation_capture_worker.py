#!/usr/bin/env python3
"""Disposable microphone capture worker for LWhis Dictation."""

from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
import time

import numpy as np
import sounddevice as sd

from dictation_capture import release_stream_best_effort
from dictation_input import resolve_input_identity
from audio_capture import preferred_input_channels


def _emit(event_type, **fields):
    payload = {"type": event_type}
    payload.update(fields)
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _json_safe(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _start_stop_listener(stop_event):
    def read_commands():
        try:
            for line in sys.stdin:
                try:
                    command = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(command, dict) and command.get("type") == "stop":
                    return
        finally:
            # EOF means the parent exited or closed the capture session.
            stop_event.set()

    thread = threading.Thread(
        target=read_commands,
        name="lwhis-dictation-capture-worker-commands",
        daemon=True,
    )
    thread.start()
    return thread


def _enough_input_available(stream, block_size):
    if not hasattr(stream, "read_available"):
        return True
    try:
        return int(stream.read_available) >= int(block_size)
    except Exception:
        return True


def _emit_chunk(chunk):
    array = np.asarray(chunk, dtype=np.float32)
    _emit(
        "chunk",
        dtype="float32",
        shape=list(array.shape),
        data=base64.b64encode(array.tobytes()).decode("ascii"),
    )


def _input_devices():
    devices = [_json_safe(dict(device)) for device in sd.query_devices()]
    apis = sd.query_hostapis()
    for device in devices:
        device["hostapi_name"] = apis[device["hostapi"]]["name"]
    return devices


def _run_query_devices(args):
    try:
        devices = _input_devices()
        metadata = {}
        if args.include_default_input:
            metadata["default_input"] = int(sd.default.device[0])
    except Exception as exc:
        _emit("error", message=str(exc))
        return 1
    _emit("devices", devices=devices, **metadata)
    return 0


def _capture_kwargs(args):
    kwargs = {
        "samplerate": int(args.sample_rate),
        "channels": int(args.channels),
        "dtype": "float32",
    }
    device_index = args.device
    identity = getattr(args, "device_identity", None)
    if identity is not None:
        try:
            devices = _input_devices()
            device_index = resolve_input_identity(devices, identity)
            if device_index is None:
                raise RuntimeError("Selected input is missing or ambiguous; using the system default.")
            kwargs["channels"] = preferred_input_channels(devices[device_index])
        except Exception as exc:
            _emit("device_settings_fallback", device_index=args.device, error=str(exc))
            return {"samplerate": int(args.sample_rate), "channels": 1, "dtype": "float32"}
    if device_index is None:
        return kwargs
    try:
        check_started_at = time.perf_counter()
        sd.check_input_settings(device=int(device_index), **kwargs)
        _emit(
            "device_settings_checked",
            check_elapsed_ms=(time.perf_counter() - check_started_at) * 1000.0,
            device_index=int(device_index),
            channels=kwargs["channels"],
        )
        kwargs["device"] = int(device_index)
        return kwargs
    except Exception as exc:
        _emit(
            "device_settings_fallback",
            device_index=int(args.device),
            error=str(exc),
        )
        return {
            "samplerate": int(args.sample_rate),
            "channels": 1,
            "dtype": "float32",
        }


def _run_capture(args):
    stop_event = threading.Event()
    _start_stop_listener(stop_event)
    stream = None
    try:
        kwargs = _capture_kwargs(args)
        _emit(
            "stream_opening",
            device_index=kwargs.get("device", "default"),
            channels=kwargs["channels"],
        )
        stream_open_started_at = time.perf_counter()
        stream = sd.InputStream(**kwargs)
        _emit(
            "stream_opened",
            stream_open_ms=(time.perf_counter() - stream_open_started_at) * 1000.0,
        )
        _emit("stream_starting")
        stream_start_started_at = time.perf_counter()
        stream.start()
        _emit(
            "stream_started",
            stream_start_ms=(time.perf_counter() - stream_start_started_at) * 1000.0,
        )
        while not stop_event.is_set():
            if not _enough_input_available(stream, args.block_size):
                time.sleep(0.01)
                continue
            chunk, _ = stream.read(args.block_size)
            _emit_chunk(chunk)
    except Exception as exc:
        _emit("error", message=str(exc))
        return 1
    finally:
        if stream is not None:
            _emit("release_started")
            ok = release_stream_best_effort(
                stream,
                log=lambda message: _emit("release_log", message=message),
                abort_timeout_seconds=args.abort_timeout,
                close_timeout_seconds=args.close_timeout,
            )
            _emit("release_finished", ok=bool(ok))
    return 0


def _make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    query = subparsers.add_parser("query-devices")
    query.add_argument("--include-default-input", action="store_true")

    capture = subparsers.add_parser("capture")
    capture.add_argument("--sample-rate", type=int, required=True)
    capture.add_argument("--channels", type=int, required=True)
    capture.add_argument("--device", type=int)
    capture.add_argument("--device-identity", type=json.loads)
    capture.add_argument("--block-size", type=int, default=512)
    capture.add_argument("--abort-timeout", type=float, default=0.5)
    capture.add_argument("--close-timeout", type=float, default=1.0)
    return parser


def main(argv=None):
    args = _make_parser().parse_args(argv)
    if args.command == "query-devices":
        return _run_query_devices(args)
    if args.command == "capture":
        return _run_capture(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
