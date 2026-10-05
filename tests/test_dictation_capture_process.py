import ast
import base64
import io
import json
from pathlib import Path
import subprocess
import threading
import unittest
from types import SimpleNamespace

import numpy as np

from dictation_capture_process import (
    DictationCaptureWorkerProcess,
    decode_audio_chunk_event,
    dictation_capture_worker_command,
    parse_worker_event_line,
    query_devices_with_worker,
)


class _Completed:
    def __init__(self, *, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class ReadinessDeviceQueryTests(unittest.TestCase):
    def test_default_input_is_requested_only_for_passive_readiness(self):
        calls = []
        def run(command, **kwargs):
            calls.append((command, kwargs))
            return _Completed(stdout=json.dumps({"type": "devices", "devices": [], "default_input": -1}))
        result = query_devices_with_worker(command=["python", "worker.py"], timeout_seconds=2,
                                          include_default_input=True, run=run)
        self.assertEqual(result, {"devices": [], "default_input": -1})
        self.assertEqual(calls[0][0][-2:], ["query-devices", "--include-default-input"])
        self.assertEqual(calls[0][1]["timeout"], 2)


class _FakeStdin:
    def __init__(self):
        self.value = ""
        self.closed = False

    def write(self, value):
        self.value += value

    def flush(self):
        pass

    def close(self):
        self.closed = True


class _TimeoutProcess:
    pid = 4242

    def __init__(self):
        self.stdin = _FakeStdin()
        self.stdout = []
        self.stderr = []
        self.returncode = None
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is not None:
            return self.returncode
        if not self.terminated:
            raise subprocess.TimeoutExpired(["worker"], timeout)
        self.returncode = -15
        return self.returncode

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True
        self.returncode = -9


class DictationCaptureProcessTests(unittest.TestCase):
    def test_worker_stops_on_parent_eof_and_explicit_stop(self):
        path = Path(__file__).resolve().parents[1] / "dictation_capture_worker.py"
        tree = ast.parse(path.read_text())
        node = next(item for item in tree.body
                    if isinstance(item, ast.FunctionDef) and item.name == "_start_stop_listener")
        for commands in ("", "invalid\n[]\n", '{"type":"stop"}\n'):
            with self.subTest(commands=commands):
                scope = {"sys": SimpleNamespace(stdin=io.StringIO(commands)),
                         "json": json, "threading": threading}
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
                stop = threading.Event()
                thread = scope["_start_stop_listener"](stop)
                thread.join(1)
                self.assertFalse(thread.is_alive())
                self.assertTrue(stop.is_set())

    def test_finish_wait_is_bounded_even_if_killed_process_does_not_exit(self):
        class StuckProcess(_TimeoutProcess):
            def wait(self, timeout=None):
                if timeout is None:
                    raise AssertionError("unbounded wait")
                raise subprocess.TimeoutExpired("worker", timeout)

            def kill(self):
                self.killed = True

        process = StuckProcess()
        results = []
        worker = DictationCaptureWorkerProcess(
            sample_rate=16000, channels=1, popen=lambda *args, **kwargs: process,
        ).start()
        for attempt in range(2):
            self.assertTrue(worker.finish_async(
                reason="test", graceful_timeout_seconds=0.01,
                terminate_timeout_seconds=0.01, on_finished=results.append,
            ))
            self.assertTrue(worker.wait_finished(1))
            self.assertEqual(len(results), attempt + 1)
            self.assertTrue(results[-1]["killed"])
            self.assertFalse(results[-1]["ok"])
            self.assertIsNone(results[-1]["exit_code"])

    def test_worker_command_uses_script_path(self):
        command = dictation_capture_worker_command(
            executable="/tmp/python",
            script_path="/tmp/dictation_capture_worker.py",
        )

        self.assertEqual(command, ["/tmp/python", "/tmp/dictation_capture_worker.py"])

    def test_parse_worker_event_line_requires_type(self):
        self.assertEqual(parse_worker_event_line('{"type":"stream_started"}')["type"], "stream_started")
        with self.assertRaises(ValueError):
            parse_worker_event_line('{"ok":true}')

    def test_decode_audio_chunk_event_restores_float32_array(self):
        audio = np.asarray([[0.25], [-0.5]], dtype=np.float32)
        event = {
            "type": "chunk",
            "dtype": "float32",
            "shape": [2, 1],
            "data": base64.b64encode(audio.tobytes()).decode("ascii"),
        }

        decoded = decode_audio_chunk_event(event)

        np.testing.assert_array_equal(decoded, audio)

    def test_query_devices_with_worker_parses_devices_event(self):
        calls = []

        def fake_run(args, **kwargs):
            calls.append((args, kwargs))
            return _Completed(
                stdout=json.dumps({
                    "type": "devices",
                    "devices": [{"name": "Built-in Microphone"}],
                }) + "\n"
            )

        devices = query_devices_with_worker(
            command=["python", "worker.py"],
            timeout_seconds=2.0,
            run=fake_run,
        )

        self.assertEqual(devices, [{"name": "Built-in Microphone"}])
        self.assertEqual(calls[0][0], ["python", "worker.py", "query-devices"])
        self.assertEqual(calls[0][1]["timeout"], 2.0)

    def test_query_devices_with_worker_prefers_structured_error(self):
        def fake_run(_args, **_kwargs):
            return _Completed(
                returncode=1,
                stdout=json.dumps({
                    "type": "error",
                    "message": "PortAudio unavailable",
                }) + "\n",
            )

        with self.assertRaisesRegex(RuntimeError, "PortAudio unavailable"):
            query_devices_with_worker(
                command=["python", "worker.py"],
                timeout_seconds=2.0,
                run=fake_run,
            )

    def test_finish_async_terminates_stuck_worker(self):
        process = _TimeoutProcess()
        finished = threading.Event()
        results = []

        worker = DictationCaptureWorkerProcess(
            command=["python", "worker.py"],
            sample_rate=16000,
            channels=1,
            popen=lambda *args, **kwargs: process,
        ).start()

        self.assertTrue(worker.finish_async(
            reason="test",
            graceful_timeout_seconds=0.01,
            terminate_timeout_seconds=0.01,
            on_finished=lambda result: (results.append(result), finished.set()),
        ))

        self.assertTrue(finished.wait(1.0))
        self.assertTrue(worker.wait_finished(1.0))
        self.assertFalse(worker.finish_async(reason="duplicate", graceful_timeout_seconds=0.01))
        self.assertTrue(process.terminated)
        self.assertFalse(process.killed)
        self.assertTrue(results[0]["forced"])
        self.assertFalse(results[0]["ok"])
        self.assertTrue(process.stdin.closed)


if __name__ == "__main__":
    unittest.main()
