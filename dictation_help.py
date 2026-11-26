"""User-facing help text for LWhis Dictation."""


DICTATION_SHORTCUTS_HELP_WIDTH = 720.0
DICTATION_SHORTCUTS_HELP_HEIGHT = 172.0


DICTATION_SHORTCUT_LINES = (
    "Right ⌘: hold to dictate; release to transcribe and paste.",
    "⇧ + Right ⌘: mixed English/Russian dictation.",
    "Right ⌘ + V: copy and paste Last Dictation; keep it on the clipboard.",
    "Escape: cancel the current dictation without pasting.",
    "⌥ + Right ⌘: restart LWhis Dictation.",
)


def dictation_shortcuts_help():
    return {
        "title": "LWhis Shortcuts",
        "message": "\n\n".join(DICTATION_SHORTCUT_LINES),
        "width": DICTATION_SHORTCUTS_HELP_WIDTH,
        "height": DICTATION_SHORTCUTS_HELP_HEIGHT,
        "ok": "OK",
    }


def show_dictation_shortcuts_help(*, fallback_alert=None, force_fallback=False):
    alert = dictation_shortcuts_help()
    try:
        if force_fallback:
            raise RuntimeError("forced shortcuts help fallback")
        from AppKit import (
            NSAlert,
            NSFont,
            NSLineBreakByClipping,
            NSMakeRect,
            NSTextField,
        )

        ns_alert = NSAlert.alloc().init()
        ns_alert.setMessageText_(alert["title"])
        ns_alert.addButtonWithTitle_(alert["ok"])

        label = NSTextField.alloc().initWithFrame_(
            NSMakeRect(0, 0, alert["width"], alert["height"])
        )
        label.setStringValue_(alert["message"])
        label.setBezeled_(False)
        label.setDrawsBackground_(False)
        label.setEditable_(False)
        label.setSelectable_(True)
        label.setFont_(NSFont.monospacedSystemFontOfSize_weight_(13.0, 0.0))
        cell = label.cell()
        if cell is not None:
            cell.setWraps_(False)
            cell.setScrollable_(False)
            cell.setLineBreakMode_(NSLineBreakByClipping)
        ns_alert.setAccessoryView_(label)
        return ns_alert.runModal()
    except Exception:
        if fallback_alert is not None:
            return fallback_alert(alert["title"], alert["message"], ok=alert["ok"])
        raise
