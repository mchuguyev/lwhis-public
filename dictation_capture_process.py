"""Parent-side controller for disposable dictation capture workers."""

from __future__ import annotations

import base64
import json
import queue
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np


WORKER_SCRIPT = Path(__file__).with_name("dictation_capture_worker.py")


def dictation_capture_worker_command(*, executable=None, script_path=None):
    return [
        str(executable or sys.executable),
        str(script_path or WORKER_SCRIPT),
    ]


def parse_worker_event_line(line):
    event = json.loads(line)
    if not isinstance(event, dict):
        raise ValueError("worker event is not an object")
    event_type = event.get("type")
    if not isinstance(event_type, str) or not event_type:
        raise ValueError("worker event is missing a type")
    return event


def decode_audio_chunk_event(event):
    if event.get("type") != "chunk":
        raise ValueError("worker event is not an audio chunk")
    if event.get("dtype") != "float32":
        raise ValueError(f"unsupported audio chunk dtype: {event.get('dtype')}")
    shape = event.get("shape")
    if not isinstance(shape, list) or not shape:
        raise ValueError("audio chunk shape is invalid")
    raw = base64.b64decode(event.get("data") or "")
    return np.frombuffer(raw, dtype=np.float32).reshape(tuple(int(item) for item in shape))


def query_devices_with_worker(
    *,
    command=None,
    timeout_seconds,
    run=subprocess.run,
    include_default_input=False,
):
    query_args = ["query-devices"] + (["--include-default-input"] if include_default_input else [])
    completed = run(
        list(command or dictation_capture_worker_command()) + query_args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=float(timeout_seconds),
        check=False,
    )
    devices = None
    default_input = None
    for line in (completed.stdout or "").splitlines():
        event = parse_worker_event_line(line)
        if event.get("type") == "devices":
            devices = list(event.get("devices") or [])
            default_input = event.get("default_input")
        if event.get("type") == "error":
            raise RuntimeError(event.get("message") or "worker device query failed")
    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()
        raise RuntimeError(stderr or f"worker exited with {completed.returncode}")
    if devices is not None:
        if include_default_input:
            return {"devices": devices, "default_input": default_input}
        return devices
    raise RuntimeError("worker did not return devices")


class DictationCaptureWorkerProcess:
    def __init__(
        self,
        *,
        command=None,
        sample_rate,
        channels,
        device_index=None,
        device_identity=None,
        block_size=512,
        abort_timeout_seconds=0.5,
        close_timeout_seconds=1.0,
        log=None,
        popen=subprocess.Popen,
    ):
        self._command = list(command or dictation_capture_worker_command())
        self._sample_rate = int(sample_rate)
        self._channels = int(channels)
        self._device_index = device_index
        self._device_identity = device_identity
        self._block_size = int(block_size)
        self._abort_timeout_seconds = float(abort_timeout_seconds)
        self._close_timeout_seconds = float(close_timeout_seconds)
        self._log = log
        self._popen = popen
        self._process = None
        self._events = queue.Queue()
        self._finish_lock = threading.Lock()
        self._finish_started = False
        self._finished = threading.Event()

    @property
    def pid(self):
        process = self._process
        return getattr(process, "pid", None)

    def start(self):
        if self._process is not None:
            raise RuntimeError("capture worker already started")
        args = [
            *self._command,
            "capture",
            "--sample-rate",
            str(self._sample_rate),
            "--channels",
            str(self._channels),
            "--block-size",
            str(self._block_size),
            "--abort-timeout",
            str(self._abort_timeout_seconds),
            "--close-timeout",
            str(self._close_timeout_seconds),
        ]
        if self._device_index is not None:
            args.extend(["--device", str(int(self._device_index))])
        if self._device_identity is not None:
            args.extend(["--device-identity", json.dumps(self._device_identity)])
        self._process = self._popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._start_reader_threads()
        return self

    def poll(self):
        if self._process is None:
            return None
        return self._process.poll()

    def is_alive(self):
        return self._process is not None and self._process.poll() is None

    def next_event(self, *, timeout_seconds):
        try:
            return self._events.get(timeout=max(0.0, float(timeout_seconds)))
        except queue.Empty:
            return None

    def request_stop(self):
        process = self._process
        if process is None or process.poll() is not None:
            return False
        stdin = process.stdin
        if stdin is None:
            return False
        try:
            stdin.write(json.dumps({"type": "stop"}) + "\n")
            stdin.flush()
            stdin.close()
            return True
        except (BrokenPipeError, OSError, ValueError):
            return False

    def finish_async(
        self,
        *,
        reason,
        graceful_timeout_seconds,
        terminate_timeout_seconds=0.5,
        on_finished=None,
    ):
        with self._finish_lock:
            if self._finish_started and not (self._finished.is_set() and self.is_alive()):
                return False
            self._finish_started = True
            self._finished.clear()
        thread = threading.Thread(
            target=self._finish,
            kwargs={
                "reason": reason,
                "graceful_timeout_seconds": graceful_timeout_seconds,
                "terminate_timeout_seconds": terminate_timeout_seconds,
                "on_finished": on_finished,
            },
            name="lwhis-dictation-capture-worker-finish",
            daemon=True,
        )
        thread.start()
        return True

    def _start_reader_threads(self):
        threading.Thread(
            target=self._read_stdout,
            name="lwhis-dictation-capture-worker-stdout",
            daemon=True,
        ).start()
        threading.Thread(
            target=self._read_stderr,
            name="lwhis-dictation-capture-worker-stderr",
            daemon=True,
        ).start()

    def _read_stdout(self):
        process = self._process
        stdout = getattr(process, "stdout", None)
        if stdout is None:
            return
        for line in stdout:
            try:
                self._events.put(parse_worker_event_line(line))
            except Exception as exc:
                if self._log is not None:
                    self._log(f"[dictation] capture worker event ignored: {exc}")
        self._events.put({
            "type": "worker_output_closed",
            "returncode": process.poll() if process is not None else None,
        })

    def _read_stderr(self):
        process = self._process
        stderr = getattr(process, "stderr", None)
        if stderr is None:
            return
        for line in stderr:
            message = line.rstrip()
            if message and self._log is not None:
                self._log(f"[dictation] capture worker stderr: {message}")

    def _finish(
        self,
        **kwargs,
    ):
        try:
            self._finish_process(**kwargs)
        finally:
            self._finished.set()

    def wait_finished(self, timeout_seconds):
        return self._finished.wait(timeout=max(0.0, float(timeout_seconds)))

    def _finish_process(
        self,
        *,
        reason,
        graceful_timeout_seconds,
        terminate_timeout_seconds,
        on_finished,
    ):
        process = self._process
        pid = self.pid
        stop_requested = self.request_stop()
        forced = False
        killed = False
        returncode = None
        if process is not None:
            try:
                returncode = process.wait(timeout=max(0.0, float(graceful_timeout_seconds)))
            except subprocess.TimeoutExpired:
                forced = True
                if self._log is not None:
                    self._log(
                        "[dictation] capture worker stop timed out "
                        f"after {float(graceful_timeout_seconds):g}s "
                        f"pid={pid} reason={reason}"
                    )
                try:
                    process.terminate()
                    returncode = process.wait(
                        timeout=max(0.0, float(terminate_timeout_seconds))
                    )
                except subprocess.TimeoutExpired:
                    killed = True
                    process.kill()
                    try:
                        returncode = process.wait(
                            timeout=max(0.1, float(terminate_timeout_seconds))
                        )
                    except subprocess.TimeoutExpired:
                        returncode = process.poll()
        result = {
            "ok": bool(returncode == 0 and not forced),
            "pid": pid,
            "exit_code": returncode,
            "forced": forced,
            "killed": killed,
            "stop_requested": stop_requested,
        }
        if on_finished is not None:
            on_finished(result)
