"""Consume Right Command+V before the foreground app sees an ordinary paste."""

import ctypes


KEY_DOWN = 10
KEY_UP = 11
FLAGS_CHANGED = 12
V_KEY = 9
RIGHT_COMMAND_KEY = 54
COMMAND_FLAG = 1 << 20
RIGHT_COMMAND_FLAG = 0x10
LEFT_COMMAND_FLAG = 0x08
OTHER_MODIFIERS = (1 << 17) | (1 << 18) | (1 << 19)
PASTE_LAST_EVENT_TAG = 0x4C574850
TAP_DISABLED_EVENTS = (0xFFFFFFFE, 0xFFFFFFFF)


class PasteLastChord:
    def __init__(self):
        self.command_consumed = False
        self._v_down = False

    def handle(self, event_type, key_code, flags, *, repeat=False, tag=0):
        if tag == PASTE_LAST_EVENT_TAG:
            return "pass"
        if event_type == FLAGS_CHANGED:
            if key_code == RIGHT_COMMAND_KEY and not flags & RIGHT_COMMAND_FLAG:
                self.command_consumed = False
            return "pass"
        if key_code != V_KEY:
            return "pass"
        if event_type == KEY_UP:
            if self._v_down:
                self._v_down = False
                return "swallow"
            return "pass"
        if event_type != KEY_DOWN:
            return "pass"
        if self._v_down:
            return "swallow"
        if (not repeat and flags & COMMAND_FLAG and flags & RIGHT_COMMAND_FLAG
                and not flags & (OTHER_MODIFIERS | LEFT_COMMAND_FLAG)):
            self.command_consumed = True
            self._v_down = True
            return "trigger"
        return "pass"


class PasteLastEventTap:
    """An active session tap on the main run loop; callbacks must not wait."""

    def __init__(self, on_trigger, *, log=None):
        self.chord = PasteLastChord()
        self._on_trigger = on_trigger
        self._log = log or (lambda _: None)
        self._tap = None
        self._source = None
        self._loop = None
        self._callback = None

    @property
    def command_consumed(self):
        return self.chord.command_consumed

    def start(self):
        if self._tap:
            return True
        self._cg = ctypes.CDLL(
            "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        self._cf = ctypes.CDLL(
            "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        callback_type = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p)
        self._cg.CGEventTapCreate.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
            callback_type, ctypes.c_void_p,
        ]
        self._cg.CGEventTapCreate.restype = ctypes.c_void_p
        self._cg.CGEventGetFlags.argtypes = [ctypes.c_void_p]
        self._cg.CGEventGetFlags.restype = ctypes.c_uint64
        self._cg.CGEventGetIntegerValueField.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self._cg.CGEventGetIntegerValueField.restype = ctypes.c_int64
        self._cg.CGEventTapEnable.argtypes = [ctypes.c_void_p, ctypes.c_bool]
        self._cg.CGEventTapEnable.restype = None
        self._cf.CFMachPortCreateRunLoopSource.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long]
        self._cf.CFMachPortCreateRunLoopSource.restype = ctypes.c_void_p
        self._cf.CFRunLoopGetMain.restype = ctypes.c_void_p
        self._cf.CFRunLoopAddSource.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        self._cf.CFRunLoopAddSource.restype = None
        self._cf.CFRunLoopRemoveSource.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        self._cf.CFRunLoopRemoveSource.restype = None
        self._cf.CFMachPortInvalidate.argtypes = [ctypes.c_void_p]
        self._cf.CFMachPortInvalidate.restype = None
        self._cf.CFRelease.argtypes = [ctypes.c_void_p]
        self._cf.CFRelease.restype = None
        self._mode = ctypes.c_void_p.in_dll(self._cf, "kCFRunLoopCommonModes")
        self._callback = callback_type(self._handle_event)
        mask = (1 << KEY_DOWN) | (1 << KEY_UP) | (1 << FLAGS_CHANGED)
        self._tap = self._cg.CGEventTapCreate(1, 0, 0, mask, self._callback, None)
        if not self._tap:
            return False
        self._source = self._cf.CFMachPortCreateRunLoopSource(None, self._tap, 0)
        if not self._source:
            self.close()
            return False
        self._loop = self._cf.CFRunLoopGetMain()
        self._cf.CFRunLoopAddSource(self._loop, self._source, self._mode)
        self._cg.CGEventTapEnable(self._tap, True)
        return True

    def _handle_event(self, _proxy, event_type, event, _refcon):
        if event_type in TAP_DISABLED_EVENTS:
            if self._tap:
                self._cg.CGEventTapEnable(self._tap, True)
            return event
        action = "pass"
        try:
            action = self.chord.handle(
                event_type,
                self._cg.CGEventGetIntegerValueField(event, 9),
                self._cg.CGEventGetFlags(event),
                repeat=bool(self._cg.CGEventGetIntegerValueField(event, 8)),
                tag=self._cg.CGEventGetIntegerValueField(event, 42),
            )
            if action == "trigger":
                self._on_trigger()
        except Exception as exc:
            self._log(f"[hotkey] Last Dictation shortcut failed: {exc}")
        return event if action == "pass" else None

    def close(self):
        if self._source:
            if self._loop:
                self._cf.CFRunLoopRemoveSource(self._loop, self._source, self._mode)
            self._cf.CFRelease(self._source)
            self._source = None
        if self._tap:
            self._cg.CGEventTapEnable(self._tap, False)
            self._cf.CFMachPortInvalidate(self._tap)
            self._cf.CFRelease(self._tap)
            self._tap = None
        self._loop = None
