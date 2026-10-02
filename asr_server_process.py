"""Process management helpers for the local ASR server."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from urllib import error, request

from asr_client import DEFAULT_ASR_SERVER_URL


ASR_SERVER_READY_TIMEOUT_SECONDS = 5.0
ASR_SERVER_PROCESS_NAME = "LWhis ASR Server"
ASR_TRACKER_PROCESS_NAME = "LWhis ASR Tracker"
OPEN_COMMAND = "/usr/bin/open"


def asr_server_endpoint():
    return os.environ.get("LWHIS_ASR_SERVER_URL", DEFAULT_ASR_SERVER_URL).rstrip("/")


def is_asr_server_healthy(endpoint=None, *, timeout=0.25):
    endpoint = (endpoint or asr_server_endpoint()).rstrip("/")
    try:
        with request.urlopen(f"{endpoint}/health", timeout=timeout) as response:
            return int(getattr(response, "status", 200)) == 200
    except (OSError, error.URLError):
        return False


def resolve_server_root(app_dir=None):
    app_dir = Path(app_dir or Path(__file__).resolve().parent)
    env_root = os.environ.get("LWHIS_ASR_SERVER_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    if (app_dir / "asr_server.py").is_file():
        return app_dir
    common_root = os.environ.get("LWHIS_COMMON_ROOT")
    if common_root:
        candidate = Path(common_root).expanduser().resolve()
        if (candidate / "asr_server.py").is_file():
            return candidate
    sibling = app_dir.parent / "lwhis"
    if sibling != app_dir and (sibling / "asr_server.py").exists():
        return sibling
    return app_dir


def app_bundle_contents_dir_for_executable(executable=None):
    path = Path(executable or sys.executable)
    if (
        path.parent.name in {"MacOS", "Helpers"}
        and path.parent.parent.name == "Contents"
        and path.parent.parent.parent.suffix == ".app"
    ):
        return path.parent.parent
    return None


def bundled_helper_executable(helper_name, *, executable=None):
    contents_dir = app_bundle_contents_dir_for_executable(executable)
    if contents_dir is None:
        return None
    for helper_app in bundled_helper_app_candidates(helper_name, executable=executable):
        helper_app_executable = helper_app / "Contents" / "MacOS" / helper_name
        if helper_app_executable.exists():
            return str(helper_app_executable)
    candidate = contents_dir / "Helpers" / helper_name
    if candidate.exists():
        return str(candidate)
    return None


def bundled_helper_app_candidates(helper_name, *, executable=None):
    contents_dir = app_bundle_contents_dir_for_executable(executable)
    if contents_dir is None:
        return []
    candidates = [contents_dir / "Helpers" / f"{helper_name}.app"]
    if (
        contents_dir.parent.suffix == ".app"
        and contents_dir.parent.parent.name == "Helpers"
        and contents_dir.parent.parent.parent.name == "Contents"
    ):
        candidates.append(contents_dir.parent.parent / f"{helper_name}.app")
    return candidates


def bundled_helper_app(helper_name, *, executable=None):
    for candidate in bundled_helper_app_candidates(helper_name, executable=executable):
        helper_app_executable = candidate / "Contents" / "MacOS" / helper_name
        if helper_app_executable.exists():
            return str(candidate)
    return None


def asr_tracker_python_executable(*, executable=None):
    env_helper = os.environ.get("LWHIS_ASR_TRACKER_HELPER")
    if env_helper:
        return str(Path(env_helper).expanduser())
    return bundled_helper_executable(ASR_TRACKER_PROCESS_NAME, executable=executable)


def configure_asr_tracker_executable(*, executable=None):
    tracker_executable = asr_tracker_python_executable(executable=executable)
    if not tracker_executable:
        return None
    import multiprocessing

    multiprocessing.set_executable(tracker_executable)
    return tracker_executable


def asr_server_python_executable(*, executable=None):
    env_helper = os.environ.get("LWHIS_ASR_SERVER_HELPER")
    if env_helper:
        return str(Path(env_helper).expanduser())
    return bundled_helper_executable(ASR_SERVER_PROCESS_NAME, executable=executable) or str(
        executable or sys.executable
    )


def asr_server_launch_spec(*, executable=None, server_root=None):
    # Native helpers reset cwd to their product; a script path also sets sys.path[0].
    server_script = str(Path(server_root or resolve_server_root()).resolve() / "asr_server.py")
    env_helper = os.environ.get("LWHIS_ASR_SERVER_HELPER")
    if env_helper:
        return {
            "args": [ASR_SERVER_PROCESS_NAME, server_script],
            "executable": str(Path(env_helper).expanduser()),
        }
    helper_app = bundled_helper_app(ASR_SERVER_PROCESS_NAME, executable=executable)
    if helper_app:
        return {
            "args": [OPEN_COMMAND, "-n", "-W", "-g", "-j", helper_app, "--args", server_script],
            "executable": None,
        }
    return {
        "args": [ASR_SERVER_PROCESS_NAME, server_script],
        "executable": asr_server_python_executable(executable=executable),
    }


def start_asr_server_process():
    server_root = resolve_server_root()
    launch_spec = asr_server_launch_spec(server_root=server_root)
    env = dict(os.environ)
    env["LWHIS_ASR_SERVER_CHILD"] = "1"
    kwargs = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "env": env,
        "cwd": str(server_root),
    }
    if launch_spec["executable"]:
        kwargs["executable"] = launch_spec["executable"]
    return subprocess.Popen(
        launch_spec["args"],
        **kwargs,
    )


def ensure_asr_server_running(endpoint=None):
    endpoint = (endpoint or asr_server_endpoint()).rstrip("/")
    if is_asr_server_healthy(endpoint):
        return True
    process = start_asr_server_process()
    deadline = time.monotonic() + ASR_SERVER_READY_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return is_asr_server_healthy(endpoint)
        if is_asr_server_healthy(endpoint):
            return True
        time.sleep(0.05)
    return is_asr_server_healthy(endpoint)
