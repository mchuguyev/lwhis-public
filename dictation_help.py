"""User-facing help text for LWhis Dictation."""


def dictation_shortcuts_help():
    return {
        "title": "LWhis Shortcuts",
        "message": "\n".join([
            "Right Command: hold to dictate, release to transcribe and paste.",
            "Shift + Right Command: mixed English/Russian dictation.",
            "Option + Right Command: restart LWhis Dictation.",
            "Right Command again while recording: stop the active capture.",
        ]),
        "ok": "OK",
    }
