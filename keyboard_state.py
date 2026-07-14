"""Keyboard state helpers for dictation fail-safes."""

import ctypes


RIGHT_COMMAND_KEY_CODE = 54
LEFT_COMMAND_KEY_CODE = 55
COMMAND_KEY_CODES = (LEFT_COMMAND_KEY_CODE, RIGHT_COMMAND_KEY_CODE)
LEFT_SHIFT_KEY_CODE = 56
RIGHT_SHIFT_KEY_CODE = 60
SHIFT_KEY_CODES = (LEFT_SHIFT_KEY_CODE, RIGHT_SHIFT_KEY_CODE)
LEFT_OPTION_KEY_CODE = 58
RIGHT_OPTION_KEY_CODE = 61
OPTION_KEY_CODES = (LEFT_OPTION_KEY_CODE, RIGHT_OPTION_KEY_CODE)
CG_EVENT_SOURCE_STATE_HID_SYSTEM = 1
_APPLICATION_SERVICES = None


def _application_services():
    global _APPLICATION_SERVICES
    if _APPLICATION_SERVICES is None:
        framework = "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        _APPLICATION_SERVICES = ctypes.CDLL(framework)
    return _APPLICATION_SERVICES


def key_is_pressed(key_code, *, state_id=CG_EVENT_SOURCE_STATE_HID_SYSTEM):
    try:
        app_services = _application_services()
        app_services.CGEventSourceKeyState.argtypes = [ctypes.c_int, ctypes.c_uint16]
        app_services.CGEventSourceKeyState.restype = ctypes.c_bool
        return bool(app_services.CGEventSourceKeyState(int(state_id), int(key_code)))
    except Exception:
        return None


def any_key_is_pressed(key_codes, *, state_id=CG_EVENT_SOURCE_STATE_HID_SYSTEM, reader=key_is_pressed):
    saw_unknown = False
    for key_code in key_codes:
        pressed = reader(key_code, state_id=state_id)
        if pressed is True:
            return True
        if pressed is None:
            saw_unknown = True
    if saw_unknown:
        return None
    return False


def should_continue_dictation_recording(
    *,
    recording,
    key_pressed,
    elapsed_seconds,
    max_seconds,
    key_state_grace_seconds=0.0,
    physical_key_seen_down=False,
    key_up_elapsed_seconds=None,
    release_confirm_seconds=0.0,
):
    if not bool(recording):
        return False
    if max_seconds is not None and float(elapsed_seconds or 0.0) >= float(max_seconds):
        return False
    if float(elapsed_seconds or 0.0) < float(key_state_grace_seconds or 0.0):
        return True
    if key_pressed is False and bool(physical_key_seen_down):
        if key_up_elapsed_seconds is None:
            return False
        return float(key_up_elapsed_seconds) < float(release_confirm_seconds or 0.0)
    return True


def should_cancel_before_capture_ready(*, recording, key_pressed):
    return bool(recording) and key_pressed is False
