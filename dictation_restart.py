"""Lightweight helpers for restarting the Dictation app."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from keyboard_state import OPTION_KEY_CODES, RIGHT_COMMAND_KEY_CODE


RESTART_HUD_VISIBLE_SECONDS = 3.0
RESTART_RELAUNCH_DELAY_SECONDS = 1.25
RESTART_RELAUNCH_WAIT_TIMEOUT_SECONDS = 2.0
RESTART_RELAUNCH_WATCH_SECONDS = 2.0
RESTART_RELAUNCH_CONFIRM_TIMEOUT_SECONDS = 45.0
RESTART_RELAUNCH_RETRY_INTERVAL_SECONDS = 3.0
DICTATION_RESTART_PROCESS_NAME = "LWhis Dictation Restart"

_DELAYED_RELAUNCH_SCRIPT = r"""
import fcntl, json, os, subprocess, sys, time

command = json.loads(sys.argv[1])
delay = float(sys.argv[2])
wait_pid = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else 0
wait_timeout = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
log_path = sys.argv[5] if len(sys.argv) > 5 else ""
watch_timeout = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
confirm_lock_path = sys.argv[7] if len(sys.argv) > 7 else ""
confirm_timeout = float(sys.argv[8]) if len(sys.argv) > 8 else 0.0
retry_interval = float(sys.argv[9]) if len(sys.argv) > 9 else 0.0
fallback_command = json.loads(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] else []


def _launch_environment():
    env = os.environ.copy()
    env.pop("HF_HUB_OFFLINE", None)
    env.pop("TRANSFORMERS_OFFLINE", None)
    return env


def _log(message):
    if not log_path:
        return
    try:
        log_dir = os.path.dirname(log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        with open(log_path, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [dictation] restart helper {message}\n")
    except Exception:
        pass


def _lock_is_held():
    if not confirm_lock_path:
        return False
    try:
        lock_dir = os.path.dirname(confirm_lock_path)
        if lock_dir:
            os.makedirs(lock_dir, exist_ok=True)
        handle = open(confirm_lock_path, "a")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        else:
            fcntl.flock(handle, fcntl.LOCK_UN)
            return False
        finally:
            handle.close()
    except Exception as exc:
        _log(f"lock probe failed path={confirm_lock_path} error={exc}")
        return False


def _wait_until_lock_held(deadline):
    while time.monotonic() < deadline:
        if _lock_is_held():
            return True
        time.sleep(0.1)
    return _lock_is_held()


def _snippet(value, limit=800):
    if not value:
        return ""
    value = str(value).replace("\n", "\\n")
    if len(value) > limit:
        return value[-limit:]
    return value


def _spawn_attempt(attempt, launch_command, mode):
    capture_output = mode == "fallback"
    try:
        process = subprocess.Popen(
            launch_command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if capture_output else subprocess.DEVNULL,
            stderr=subprocess.PIPE if capture_output else subprocess.DEVNULL,
            text=capture_output,
            close_fds=True,
            env=_launch_environment(),
            start_new_session=True,
        )
    except Exception as exc:
        _log(f"spawn failed attempt={attempt} mode={mode} error={exc}")
        return None

    _log(f"spawned attempt={attempt} mode={mode} pid={getattr(process, 'pid', 0)} command={launch_command}")
    if watch_timeout <= 0.0:
        return process
    try:
        if capture_output:
            stdout, stderr = process.communicate(timeout=watch_timeout)
            returncode = process.returncode
        else:
            stdout = ""
            stderr = ""
            returncode = process.wait(timeout=watch_timeout)
    except subprocess.TimeoutExpired:
        _log(f"spawn still running after {watch_timeout:g}s attempt={attempt} mode={mode} pid={getattr(process, 'pid', 0)}")
    else:
        detail = ""
        stdout = _snippet(stdout)
        stderr = _snippet(stderr)
        if stdout:
            detail += f" stdout={stdout!r}"
        if stderr:
            detail += f" stderr={stderr!r}"
        _log(f"spawn exited attempt={attempt} mode={mode} pid={getattr(process, 'pid', 0)} returncode={returncode}{detail}")
    return process


_log(
    f"started delay={delay:g} wait_pid={wait_pid} wait_timeout={wait_timeout:g} "
    f"watch_timeout={watch_timeout:g} confirm_lock={confirm_lock_path} "
    f"confirm_timeout={confirm_timeout:g} retry_interval={retry_interval:g} "
    f"command={command} fallback_command={fallback_command}"
)
time.sleep(delay)
if wait_pid > 0 and wait_timeout > 0.0:
    deadline = time.monotonic() + wait_timeout
    released = False
    while time.monotonic() < deadline:
        try:
            os.kill(wait_pid, 0)
        except ProcessLookupError:
            released = True
            break
        except PermissionError:
            released = True
            break
        time.sleep(0.05)
    if released:
        _log(f"old process released wait_pid={wait_pid}")
    else:
        _log(f"old process wait timeout wait_pid={wait_pid}")

if not confirm_lock_path or confirm_timeout <= 0.0:
    _spawn_attempt(1, command, "primary")
else:
    deadline = time.monotonic() + confirm_timeout
    attempt = 1
    while True:
        use_fallback = bool(fallback_command) and attempt > 1
        launch_command = fallback_command if use_fallback else command
        mode = "fallback" if use_fallback else "primary"
        _spawn_attempt(attempt, launch_command, mode)
        if _lock_is_held():
            _log(f"confirmed new app lock held attempt={attempt} mode={mode}")
            break
        wait_deadline = min(deadline, time.monotonic() + max(0.1, retry_interval))
        if _wait_until_lock_held(wait_deadline):
            _log(f"confirmed new app lock held attempt={attempt} mode={mode}")
            break
        if time.monotonic() >= deadline:
            _log(f"relaunch unconfirmed after {confirm_timeout:g}s attempts={attempt}")
            break
        attempt += 1
        _log(f"relaunch not confirmed; retrying attempt={attempt}")
""".lstrip()


def app_bundle_path_for_executable(executable):
    path = Path(executable)
    if (
        path.parent.name in {"MacOS", "Helpers"}
        and path.parent.parent.name == "Contents"
        and path.parent.parent.parent.suffix == ".app"
    ):
        return path.parent.parent.parent
    return None


def bundled_helper_executable(helper_name, *, executable=None):
    bundle_path = app_bundle_path_for_executable(executable or sys.executable)
    if bundle_path is None:
        return None
    helper_app_executable = bundle_path / "Contents" / "Helpers" / f"{helper_name}.app" / "Contents" / "MacOS" / helper_name
    if helper_app_executable.exists():
        return str(helper_app_executable)
    candidate = bundle_path / "Contents" / "Helpers" / helper_name
    if candidate.exists():
        return str(candidate)
    return None


def dictation_restart_helper_executable(*, executable=None):
    return bundled_helper_executable(DICTATION_RESTART_PROCESS_NAME, executable=executable)


def relaunch_command_for_process(*, executable=None, argv=None):
    executable = str(executable or sys.executable)
    bundle_path = app_bundle_path_for_executable(executable)
    if bundle_path is not None:
        return ["/usr/bin/open", "-n", "-g", str(bundle_path)]
    args = [str(arg) for arg in (sys.argv if argv is None else argv)]
    return [executable, *args] if args else [executable]


def fallback_relaunch_command_for_process(*, executable=None, argv=None):
    executable = str(executable or sys.executable)
    if app_bundle_path_for_executable(executable) is not None:
        return [executable]
    return []


def delayed_relaunch_helper_command(
    command,
    *,
    fallback_command=None,
    helper_executable=None,
    delay_seconds=RESTART_RELAUNCH_DELAY_SECONDS,
    wait_pid=None,
    wait_timeout_seconds=RESTART_RELAUNCH_WAIT_TIMEOUT_SECONDS,
    log_path=None,
    watch_seconds=RESTART_RELAUNCH_WATCH_SECONDS,
    confirm_lock_path=None,
    confirm_timeout_seconds=RESTART_RELAUNCH_CONFIRM_TIMEOUT_SECONDS,
    retry_interval_seconds=RESTART_RELAUNCH_RETRY_INTERVAL_SECONDS,
):
    argv = [
        str(helper_executable or sys.executable),
        "-c",
        _DELAYED_RELAUNCH_SCRIPT,
        json.dumps([str(part) for part in command]),
        f"{float(delay_seconds):g}",
        str(int(wait_pid if wait_pid is not None else os.getpid())),
        f"{float(wait_timeout_seconds):g}",
    ]
    argv.extend(
        [
            str(log_path or ""),
            f"{float(watch_seconds):g}",
            str(confirm_lock_path or ""),
            f"{float(confirm_timeout_seconds):g}",
            f"{float(retry_interval_seconds):g}",
            json.dumps([str(part) for part in (fallback_command or [])]),
        ]
    )
    return argv


def restart_marker_payload(*, now=None, visible_seconds=RESTART_HUD_VISIBLE_SECONDS):
    now = time.time() if now is None else float(now)
    return {"expires_at": now + float(visible_seconds)}


def write_restart_marker(path, *, now=None, visible_seconds=RESTART_HUD_VISIBLE_SECONDS):
    try:
        marker_path = Path(path)
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        marker_path.write_text(
            json.dumps(restart_marker_payload(now=now, visible_seconds=visible_seconds)),
            encoding="utf-8",
        )
        return True
    except Exception:
        return False


def restart_marker_remaining_seconds(path, *, now=None):
    marker_path = Path(path)
    try:
        payload = json.loads(marker_path.read_text(encoding="utf-8"))
        expires_at = float(payload.get("expires_at", 0.0))
    except Exception:
        try:
            marker_path.unlink()
        except OSError:
            pass
        return 0.0
    now = time.time() if now is None else float(now)
    remaining = expires_at - now
    try:
        marker_path.unlink()
    except OSError:
        pass
    if remaining <= 0.0:
        return 0.0
    return remaining


def restart_modifier_hotkey_pressed(
    key_code,
    flags,
    *,
    command_mask,
    option_mask,
    right_command_down=None,
):
    if not (int(flags) & int(command_mask)) or not (int(flags) & int(option_mask)):
        return False
    if int(key_code) == RIGHT_COMMAND_KEY_CODE:
        return True
    if int(key_code) in OPTION_KEY_CODES:
        return bool(right_command_down)
    return False
