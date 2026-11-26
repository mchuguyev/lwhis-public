import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


AUDIO_MODE_OFF = "off"
AUDIO_MODE_DUCK = "duck"
AUDIO_MODE_MUTE = "mute"
AUDIO_MODES = (AUDIO_MODE_OFF, AUDIO_MODE_DUCK, AUDIO_MODE_MUTE)
AUDIO_MODE_LABELS = {
    AUDIO_MODE_OFF: "Off",
    AUDIO_MODE_DUCK: "Duck 50%",
    AUDIO_MODE_MUTE: "Mute",
}
DEFAULT_AUDIO_MODE = AUDIO_MODE_DUCK
APPLE_SCRIPT_TIMEOUT_SECONDS = 2.0


class VolumeUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class VolumeRestoreObservation:
    controller: str | None
    original_volume: int
    target_volume: int | None
    verified_at: float
    read_volume: Callable[[], int] = field(repr=False, compare=False)


def _parse_volume(value, source):
    text = str(value or "").strip()
    if not text or text.lower() == "missing value":
        raise VolumeUnavailable(f"{source} volume is unavailable")
    try:
        return max(0, min(100, int(text)))
    except ValueError as exc:
        raise VolumeUnavailable(f"{source} volume is not numeric: {text}") from exc


class AppleScriptVolumeTarget:
    def __init__(self, *, name, get_script, set_script, observation_script=None, run=subprocess.run):
        self.name = name
        self._get_script = get_script
        self._set_script = set_script
        self._observation_script = observation_script or get_script
        self._run = run

    def _run_script(self, script):
        try:
            return self._run(
                ["osascript", "-e", script],
                capture_output=True,
                check=True,
                text=True,
                timeout=APPLE_SCRIPT_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            raise VolumeUnavailable(f"{self.name} AppleScript timed out") from exc
        except subprocess.CalledProcessError as exc:
            detail = _process_error_detail(exc)
            raise VolumeUnavailable(f"{self.name} AppleScript failed: {detail}") from exc
        except OSError as exc:
            raise VolumeUnavailable(f"{self.name} AppleScript unavailable: {exc}") from exc

    def get_volume(self):
        result = self._run_script(self._get_script)
        return _parse_volume(result.stdout, self.name)

    def observe_volume(self):
        result = self._run_script(self._observation_script)
        return _parse_volume(result.stdout, self.name)

    def set_volume(self, volume):
        clamped = max(0, min(100, int(volume)))
        self._run_script(self._set_script.format(volume=clamped))
        return clamped


def _process_error_detail(exc):
    for value in (getattr(exc, "stderr", None), getattr(exc, "stdout", None)):
        if isinstance(value, bytes):
            text = value.decode(errors="replace").strip()
        else:
            text = str(value or "").strip()
        if text:
            return text
    return f"exit status {getattr(exc, 'returncode', 'unknown')}"


class VolumeController:
    def __init__(self, run=subprocess.run, *, enable_music_fallback=True):
        self._targets = [
            AppleScriptVolumeTarget(
                name="system output",
                get_script="output volume of (get volume settings)",
                set_script="set volume output volume {volume}",
                run=run,
            )
        ]
        if enable_music_fallback:
            self._targets.append(
                AppleScriptVolumeTarget(
                    name="Music",
                    get_script='tell application "Music" to get sound volume',
                    set_script='tell application "Music" to set sound volume to {volume}',
                    observation_script=(
                        'if application "Music" is running then\n'
                        'tell application "Music"\n'
                        'return sound volume\n'
                        'end tell\n'
                        'end if\nreturn missing value'
                    ),
                    run=run,
                )
            )
        self._active_target = None

    @property
    def active_target_name(self):
        if self._active_target is None:
            return None
        return self._active_target.name

    def select_target(self, name):
        for target in self._targets:
            if target.name == name:
                self._active_target = target
                return True
        return False

    def get_volume(self):
        errors = []
        for target in self._targets:
            try:
                volume = target.get_volume()
                self._active_target = target
                return volume
            except Exception as exc:
                errors.append(f"{target.name}: {exc}")
        raise VolumeUnavailable("; ".join(errors))

    def set_volume(self, volume):
        if self._active_target is not None:
            return self._active_target.set_volume(volume)
        errors = []
        for target in self._targets:
            try:
                self._active_target = target
                return target.set_volume(volume)
            except Exception as exc:
                errors.append(f"{target.name}: {exc}")
        self._active_target = None
        raise VolumeUnavailable("; ".join(errors))

    def get_active_volume(self):
        if self._active_target is None:
            raise VolumeUnavailable("no active volume target")
        return self._active_target.get_volume()

    def get_observation_reader(self):
        if self._active_target is None:
            raise VolumeUnavailable("no active volume target")
        return self._active_target.observe_volume


class AudioDucker:
    def __init__(self, controller=None, *, state_path=None, log=None, on_restore_verified=None):
        self._controller = controller or VolumeController()
        self._state_path = Path(state_path) if state_path is not None else None
        self._log = log
        self._on_restore_verified = on_restore_verified
        self._original_volume = None
        self._target_volume = None
        self._mode = AUDIO_MODE_OFF

    @property
    def has_pending_restore(self):
        return self._original_volume is not None

    def begin(self, mode):
        if mode not in AUDIO_MODES:
            mode = DEFAULT_AUDIO_MODE
        if mode == AUDIO_MODE_OFF:
            return False
        if self._original_volume is not None:
            return False
        if self._state_path is not None and self._state_path.exists():
            if not self.restore_pending_state():
                return False
        try:
            original = self._controller.get_volume()
            target = self._target_for_mode(mode, original)
            if target == original:
                return False
            self._write_state(original, target, mode, getattr(self._controller, "active_target_name", None))
            # A timed-out setter may already have changed the volume.
            self._original_volume = original
            self._target_volume = target
            self._mode = mode
            self._controller.set_volume(target)
            self._note(
                f"[audio] {AUDIO_MODE_LABELS[mode]} using {getattr(self._controller, 'active_target_name', 'volume')} "
                f"original_volume={original} target_volume={target}"
            )
            return True
        except Exception as exc:
            self._note(
                f"[audio] duck failed: {exc} "
                f"controller={getattr(self._controller, 'active_target_name', None)} "
                f"original_volume={self._original_volume} target_volume={self._target_volume}"
            )
            return False

    def restore(self):
        if self._original_volume is None:
            return False
        original = self._original_volume
        target = self._target_volume
        actual = None
        try:
            self._controller.set_volume(original)
            actual = self._controller.get_active_volume()
            if actual != original:
                raise VolumeUnavailable(
                    f"volume remains at {actual} instead of {original}"
                )
            verified_at = time.monotonic()
            self._delete_state()
            self._original_volume = None
            self._target_volume = None
            self._mode = AUDIO_MODE_OFF
            self._note(
                f"[audio] restore verified controller={getattr(self._controller, 'active_target_name', None)} "
                f"original_volume={original} target_volume={target} observed_volume={actual}"
            )
        except Exception as exc:
            self._note(
                f"[audio] restore failed: {exc} "
                f"controller={getattr(self._controller, 'active_target_name', None)} "
                f"original_volume={original} target_volume={target} observed_volume={actual}"
            )
            return False

        if self._on_restore_verified is not None:
            try:
                self._on_restore_verified(VolumeRestoreObservation(
                    controller=getattr(self._controller, "active_target_name", None),
                    original_volume=original,
                    target_volume=target,
                    verified_at=verified_at,
                    read_volume=self._controller.get_observation_reader(),
                ))
            except Exception as exc:
                self._note(f"[audio] restore observation scheduling failed: {exc}")
        return True

    def restore_pending_state(self):
        if self._original_volume is not None:
            return self.restore()
        if self._state_path is None or not self._state_path.exists():
            return False
        try:
            state = json.loads(self._state_path.read_text())
            original = _parse_volume(state["original_volume"], "saved")
            controller_name = state.get("controller")
            if controller_name and hasattr(self._controller, "select_target"):
                if not self._controller.select_target(controller_name):
                    raise VolumeUnavailable(f"saved volume target unavailable: {controller_name}")
            self._original_volume = original
            self._target_volume = state.get("target_volume")
            self._mode = state.get("mode", AUDIO_MODE_OFF)
            return self.restore()
        except Exception as exc:
            self._note(f"[audio] pending restore failed: {exc}")
            return False

    def _target_for_mode(self, mode, original):
        if mode == AUDIO_MODE_MUTE:
            return 0
        if mode == AUDIO_MODE_DUCK:
            if original <= 1:
                return original
            return max(1, original // 2)
        return original

    def _write_state(self, original, target, mode, controller_name=None):
        if self._state_path is None:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        self._state_path.write_text(json.dumps({
            "original_volume": original,
            "target_volume": target,
            "mode": mode,
            "controller": controller_name,
            "started_at": time.time(),
        }))

    def _delete_state(self):
        if self._state_path is None:
            return
        try:
            self._state_path.unlink()
        except FileNotFoundError:
            pass

    def _note(self, message):
        if self._log:
            self._log(message)
