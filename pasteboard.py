import ctypes
import subprocess
import time


CLIPBOARD_SETTLE_SECONDS = 0.08
PASTE_RESTORE_DELAY_SECONDS = 0.5
VIRTUAL_KEY_V = 9
CG_HID_EVENT_TAP = 0
CG_EVENT_FLAG_MASK_COMMAND = 1 << 20
CF_STRING_ENCODING_UTF8 = 0x08000100

_APPLICATION_SERVICES = None
_CORE_FOUNDATION = None


class _CFDictionaryKeyCallBacks(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_long),
        ("retain", ctypes.c_void_p),
        ("release", ctypes.c_void_p),
        ("copyDescription", ctypes.c_void_p),
        ("equal", ctypes.c_void_p),
        ("hash", ctypes.c_void_p),
    ]


class _CFDictionaryValueCallBacks(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_long),
        ("retain", ctypes.c_void_p),
        ("release", ctypes.c_void_p),
        ("copyDescription", ctypes.c_void_p),
        ("equal", ctypes.c_void_p),
    ]


def _application_services():
    global _APPLICATION_SERVICES
    if _APPLICATION_SERVICES is None:
        framework = "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        _APPLICATION_SERVICES = ctypes.CDLL(framework)
    return _APPLICATION_SERVICES


def _core_foundation():
    global _CORE_FOUNDATION
    if _CORE_FOUNDATION is None:
        framework = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        _CORE_FOUNDATION = ctypes.CDLL(framework)
    return _CORE_FOUNDATION


def _release(ref):
    if ref:
        cf = _core_foundation()
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        cf.CFRelease(ref)


def _cf_string(value):
    cf = _core_foundation()
    cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    cf.CFStringCreateWithCString.restype = ctypes.c_void_p
    return cf.CFStringCreateWithCString(None, value.encode("utf-8"), CF_STRING_ENCODING_UTF8)


def is_accessibility_trusted():
    app_services = _application_services()
    app_services.AXIsProcessTrusted.argtypes = []
    app_services.AXIsProcessTrusted.restype = ctypes.c_bool
    return bool(app_services.AXIsProcessTrusted())


def request_accessibility_permission(prompt=True, open_settings=False):
    app_services = _application_services()
    cf = _core_foundation()
    app_services.AXIsProcessTrustedWithOptions.argtypes = [ctypes.c_void_p]
    app_services.AXIsProcessTrustedWithOptions.restype = ctypes.c_bool

    key = _cf_string("AXTrustedCheckOptionPrompt")
    true_value = ctypes.c_void_p.in_dll(cf, "kCFBooleanTrue")
    false_value = ctypes.c_void_p.in_dll(cf, "kCFBooleanFalse")
    value = true_value if prompt else false_value
    keys = (ctypes.c_void_p * 1)(key)
    values = (ctypes.c_void_p * 1)(value.value)

    key_callbacks = _CFDictionaryKeyCallBacks.in_dll(cf, "kCFTypeDictionaryKeyCallBacks")
    value_callbacks = _CFDictionaryValueCallBacks.in_dll(cf, "kCFTypeDictionaryValueCallBacks")
    cf.CFDictionaryCreate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_long,
        ctypes.POINTER(_CFDictionaryKeyCallBacks),
        ctypes.POINTER(_CFDictionaryValueCallBacks),
    ]
    cf.CFDictionaryCreate.restype = ctypes.c_void_p
    options = cf.CFDictionaryCreate(
        None,
        keys,
        values,
        1,
        ctypes.byref(key_callbacks),
        ctypes.byref(value_callbacks),
    )
    try:
        trusted = bool(app_services.AXIsProcessTrustedWithOptions(options))
    finally:
        _release(options)
        _release(key)

    if open_settings and not trusted:
        open_accessibility_settings()
    return trusted


def open_accessibility_settings():
    result = subprocess.run([
        "/usr/bin/open",
        "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
    ], check=False)
    return result.returncode == 0


def accessibility_permission_alert(*, trusted, settings_opened):
    if trusted:
        return {
            "title": "Accessibility is enabled",
            "message": (
                "LWhis has Accessibility access and can use automatic paste. "
                "If paste still does not work, quit and reopen LWhis so macOS "
                "refreshes the permission state."
            ),
            "ok": "OK",
        }

    settings_note = (
        "System Settings opened. "
        if settings_opened
        else "Open System Settings > Privacy & Security > Accessibility. "
    )
    return {
        "title": "Restart LWhis after enabling Accessibility",
        "message": (
            f"{settings_note}"
            "Turn on LWhis in Accessibility, then quit and reopen LWhis. "
            "macOS may not apply the new permission to the already-running process."
        ),
        "ok": "OK",
    }


def post_paste_shortcut():
    app_services = _application_services()
    cf = _core_foundation()
    app_services.CGEventCreateKeyboardEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_bool]
    app_services.CGEventCreateKeyboardEvent.restype = ctypes.c_void_p
    app_services.CGEventSetFlags.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    app_services.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]

    events = [
        app_services.CGEventCreateKeyboardEvent(None, VIRTUAL_KEY_V, True),
        app_services.CGEventCreateKeyboardEvent(None, VIRTUAL_KEY_V, False),
    ]
    if not all(events):
        for event in events:
            _release(event)
        return False

    try:
        for event in events:
            app_services.CGEventSetFlags(event, CG_EVENT_FLAG_MASK_COMMAND)
            app_services.CGEventPost(CG_HID_EVENT_TAP, event)
        return True
    finally:
        for event in events:
            _release(event)


def _as_text(value):
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _restore_clipboard(old_clipboard, run):
    try:
        run(["pbcopy"], input=old_clipboard, check=True)
    except Exception:
        pass


def paste_text(
    text,
    run=subprocess.run,
    sleep=time.sleep,
    log=None,
    is_accessibility_trusted=is_accessibility_trusted,
    request_accessibility=request_accessibility_permission,
    post_paste_shortcut=post_paste_shortcut,
):
    def note(message):
        if log:
            log(message)

    if not is_accessibility_trusted():
        request_accessibility(prompt=True)
        note("[insert] accessibility permission is missing; clipboard was not changed")
        return False

    old_clipboard = run(["pbpaste"], capture_output=True).stdout
    copied_new_text = False
    try:
        run(["pbcopy"], input=text.encode(), check=True)
        copied_new_text = True
        sleep(CLIPBOARD_SETTLE_SECONDS)
        if not post_paste_shortcut():
            note("[insert] paste shortcut could not be posted")
            _restore_clipboard(old_clipboard, run)
            return False
        sleep(PASTE_RESTORE_DELAY_SECONDS)
        _restore_clipboard(old_clipboard, run)
        return True
    except Exception as exc:
        if copied_new_text:
            _restore_clipboard(old_clipboard, run)
        note(f"[insert] paste failed: {_as_text(exc)}")
        return False
