import ctypes
import subprocess
import threading
import time


CLIPBOARD_SETTLE_SECONDS = 0.08
PASTE_SHORTCUT_KEY_HOLD_SECONDS = 0.03
PASTE_COMPLETION_WAIT_SECONDS = 0.35
PASTE_COMPLETION_WAIT_MAX_SECONDS = 4.0
PASTE_COMPLETION_WAIT_SECONDS_PER_1000_CHARS = 1.0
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


def post_paste_shortcut(sleep=time.sleep, *, event_tag=None):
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
        if event_tag is not None:
            app_services.CGEventSetIntegerValueField.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int64]
            app_services.CGEventSetIntegerValueField.restype = None
            for event in events:
                app_services.CGEventSetIntegerValueField(event, 42, event_tag)
        app_services.CGEventSetFlags(events[0], CG_EVENT_FLAG_MASK_COMMAND)
        app_services.CGEventPost(CG_HID_EVENT_TAP, events[0])
        sleep(PASTE_SHORTCUT_KEY_HOLD_SECONDS)
        app_services.CGEventSetFlags(events[1], CG_EVENT_FLAG_MASK_COMMAND)
        app_services.CGEventPost(CG_HID_EVENT_TAP, events[1])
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


def copy_text_to_clipboard(text, run=subprocess.run, log=None):
    try:
        run(["pbcopy"], input=text.encode(), check=True)
        return True
    except Exception as exc:
        if log:
            log(f"[insert] clipboard copy failed: {_as_text(exc)}")
        return False


def _general_pasteboard():
    from AppKit import NSPasteboard

    return NSPasteboard.generalPasteboard()


def _new_pasteboard_item():
    from AppKit import NSPasteboardItem

    return NSPasteboardItem.alloc().init()


def pasteboard_snapshot(*, pasteboard=None):
    pasteboard = pasteboard or _general_pasteboard()
    snapshot = []
    for item in pasteboard.pasteboardItems() or []:
        payload = []
        for type_name in item.types() or []:
            data = item.dataForType_(type_name)
            if data is not None:
                payload.append((str(type_name), data))
        if payload:
            snapshot.append(tuple(payload))
    return tuple(snapshot)


def restore_pasteboard_snapshot(snapshot, *, pasteboard=None, item_factory=None):
    pasteboard = pasteboard or _general_pasteboard()
    item_factory = item_factory or _new_pasteboard_item
    try:
        pasteboard.clearContents()
        restored_items = []
        for payload in snapshot or ():
            item = item_factory()
            wrote_type = False
            for type_name, data in payload:
                if item.setData_forType_(data, type_name):
                    wrote_type = True
            if wrote_type:
                restored_items.append(item)
        if not restored_items:
            return True
        return bool(pasteboard.writeObjects_(restored_items))
    except Exception:
        return False


def schedule_delayed_restore(delay_seconds, callback):
    timer = threading.Timer(max(0.0, float(delay_seconds)), callback)
    timer.daemon = True
    timer.start()
    return timer


def pasteboard_change_count():
    return int(_general_pasteboard().changeCount())


class ClipboardRestoreController:
    def __init__(self):
        self.lock = threading.RLock()
        self.pending = None

    def original_snapshot(self, snapshot, change_count):
        if self.pending is not None and self.pending[1] == change_count:
            return self.pending[0]
        return snapshot()

    def claim(self, snapshot, change_count, *, read_count, restore, note):
        receipt = (snapshot, change_count)
        self.pending = receipt

        def restore_if_owned():
            with self.lock:
                if self.pending is not receipt:
                    return
                self.pending = None
                try:
                    if read_count() != change_count:
                        note("[insert] clipboard changed; restore skipped")
                        return
                    restored = restore(snapshot)
                except Exception as exc:
                    note(f"[insert] clipboard restore failed: {_as_text(exc)}")
                    return
                if restored:
                    note("[insert] paste shortcut posted; clipboard restored")
                else:
                    note("[insert] paste shortcut posted; clipboard restore failed")

        return restore_if_owned


_CLIPBOARD_RESTORE = ClipboardRestoreController()


def paste_completion_wait_seconds(text):
    length = len(str(text or ""))
    extra = (length / 1000.0) * PASTE_COMPLETION_WAIT_SECONDS_PER_1000_CHARS
    return min(PASTE_COMPLETION_WAIT_MAX_SECONDS, PASTE_COMPLETION_WAIT_SECONDS + extra)


def paste_text(
    text,
    run=subprocess.run,
    sleep=time.sleep,
    log=None,
    is_accessibility_trusted=is_accessibility_trusted,
    request_accessibility=request_accessibility_permission,
    post_paste_shortcut=post_paste_shortcut,
    snapshot_clipboard=pasteboard_snapshot,
    restore_clipboard=restore_pasteboard_snapshot,
    wait_for_clipboard_restore=True,
    schedule_restore=schedule_delayed_restore,
    clipboard_change_count=None,
    restore_controller=None,
    restore_clipboard_after_paste=True,
    can_paste=None,
):
    def note(message):
        if log:
            log(message)

    if not is_accessibility_trusted():
        request_accessibility(prompt=True)
        note("[insert] accessibility permission is missing; clipboard was not changed")
        return False

    controller = restore_controller or _CLIPBOARD_RESTORE
    read_count = clipboard_change_count or pasteboard_change_count
    restore_original_clipboard = None
    try:
        with controller.lock:
            if can_paste is not None and not can_paste():
                return False
            original_clipboard = (
                controller.original_snapshot(snapshot_clipboard, read_count())
                if restore_clipboard_after_paste else None
            )
            if not copy_text_to_clipboard(text, run, note):
                return False
            copied_change_count = read_count()
            if restore_clipboard_after_paste:
                restore_original_clipboard = controller.claim(
                    original_clipboard, copied_change_count, read_count=read_count,
                    restore=restore_clipboard, note=note,
                )
            else:
                controller.pending = None
            sleep(CLIPBOARD_SETTLE_SECONDS)
            if read_count() != copied_change_count or (can_paste is not None and not can_paste()):
                if restore_original_clipboard is not None:
                    restore_original_clipboard()
                note("[insert] clipboard changed or paste cancelled; shortcut skipped")
                return False
            if not post_paste_shortcut():
                if restore_original_clipboard is not None:
                    restore_original_clipboard()
                note("[insert] paste shortcut could not be posted; " + (
                    "clipboard restore attempted" if restore_original_clipboard is not None
                    else "text remains on clipboard"
                ))
                return False
            note("[insert] paste shortcut posted")
        if not restore_clipboard_after_paste:
            return True
        restore_delay = paste_completion_wait_seconds(text)
        if wait_for_clipboard_restore:
            sleep(restore_delay)
            restore_original_clipboard()
        else:
            schedule_restore(restore_delay, restore_original_clipboard)
        return True
    except Exception as exc:
        if restore_original_clipboard is not None:
            restore_original_clipboard()
        note(f"[insert] paste failed; clipboard restore attempted: {_as_text(exc)}")
        return False
