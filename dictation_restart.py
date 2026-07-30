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
DICTATION_RESTART_PROCESS_NAME = "LWhis Dictation Restart"

_DELAYED_RELAUNCH_SCRIPT = (
    "import json, os, subprocess, sys, time\n"
    "command = json.loads(sys.argv[1])\n"
    "delay = float(sys.argv[2])\n"
    "wait_pid = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else 0\n"
    "wait_timeout = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0\n"
    "log_path = sys.argv[5] if len(sys.argv) > 5 else ''\n"
    "def _log(message):\n"
    "    if not log_path:\n"
    "        return\n"
    "    try:\n"
    "        os.makedirs(os.path.dirname(log_path), exist_ok=True)\n"
    "        with open(log_path, 'a') as f:\n"
    "            f.write(f\"{time.strftime('%Y-%m-%d %H:%M:%S')} [dictation] restart helper {message}\\n\")\n"
    "    except Exception:\n"
    "        pass\n"
    "_log(f\"started delay={delay:g} wait_pid={wait_pid} wait_timeout={wait_timeout:g} command={command}\")\n"
    "time.sleep(delay)\n"
    "if wait_pid > 0 and wait_timeout > 0.0:\n"
    "    deadline = time.monotonic() + wait_timeout\n"
    "    released = False\n"
    "    while time.monotonic() < deadline:\n"
    "        try:\n"
    "            os.kill(wait_pid, 0)\n"
    "        except ProcessLookupError:\n"
    "            released = True\n"
    "            break\n"
    "        except PermissionError:\n"
    "            released = True\n"
    "            break\n"
    "        time.sleep(0.05)\n"
    "    if released:\n"
    "        _log(f\"old process released wait_pid={wait_pid}\")\n"
    "    else:\n"
    "        _log(f\"old process wait timeout wait_pid={wait_pid}\")\n"
    "try:\n"
    "    process = subprocess.Popen(command, close_fds=True)\n"
    "except Exception as exc:\n"
    "    _log(f\"spawn failed: {exc}\")\n"
    "else:\n"
    "    _log(f\"spawned pid={getattr(process, 'pid', 0)}\")\n"
)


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
        return [executable]
    args = [str(arg) for arg in (sys.argv if argv is None else argv)]
    return [executable, *args] if args else [executable]


def delayed_relaunch_helper_command(
    command,
    *,
    helper_executable=None,
    delay_seconds=RESTART_RELAUNCH_DELAY_SECONDS,
    wait_pid=None,
    wait_timeout_seconds=RESTART_RELAUNCH_WAIT_TIMEOUT_SECONDS,
    log_path=None,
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
    if log_path:
        argv.append(str(log_path))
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
