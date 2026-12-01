"""Compact, nonmodal keyboard shortcut reference for LWhis Dictation."""

from functools import lru_cache


DICTATION_SHORTCUTS_HELP_WIDTH = 544.0
DICTATION_SHORTCUTS_HELP_HEIGHT = 452.0
DICTATION_SHORTCUT_ROWS = (
    ("Dictate in English", "Hold to speak. Release to paste.", ("Right ⌘",)),
    ("Dictate in English + Russian", "Hold both keys. Release to paste.", ("⇧ Shift", "Right ⌘")),
    ("Paste Last Dictation", "Also keeps it on the clipboard.", ("Left ⌘", "⇧ Shift", "V")),
    ("Cancel dictation", "Stop recording or processing.", ("Esc",)),
    ("Restart LWhis", "", ("⌥ Option", "Right ⌘")),
)
_shortcuts_panel = None


def dictation_shortcuts_help():
    return {
        "title": "Keyboard shortcuts",
        "message": "\n\n".join(
            f"{action} — {' + '.join(keys)}" + (f"\n{hint}" if hint else "")
            for action, hint, keys in DICTATION_SHORTCUT_ROWS
        ),
        "width": DICTATION_SHORTCUTS_HELP_WIDTH,
        "height": DICTATION_SHORTCUTS_HELP_HEIGHT,
        "ok": "Done",
    }


@lru_cache(maxsize=1)
def _shortcuts_panel_class():
    from AppKit import NSPanel

    class LWhisShortcutsPanel(NSPanel):
        def cancelOperation_(self, sender):
            self.performClose_(sender)

    return LWhisShortcutsPanel


def _build_shortcuts_panel():
    import AppKit as AK

    width, height = DICTATION_SHORTCUTS_HELP_WIDTH, DICTATION_SHORTCUTS_HELP_HEIGHT
    panel = _shortcuts_panel_class().alloc().initWithContentRect_styleMask_backing_defer_(
        AK.NSMakeRect(0, 0, width, height),
        AK.NSWindowStyleMaskTitled | AK.NSWindowStyleMaskClosable,
        AK.NSBackingStoreBuffered, False,
    )
    panel.setTitle_("LWhis Dictation")
    panel.setReleasedWhenClosed_(False)
    panel.setFloatingPanel_(False)
    panel.setHidesOnDeactivate_(False)
    panel.setBackgroundColor_(AK.NSColor.windowBackgroundColor())
    content = panel.contentView()

    def label(parent, text, frame, *, size=14.0, secondary=False, weight=AK.NSFontWeightRegular):
        view = AK.NSTextField.labelWithString_(text)
        view.setFrame_(AK.NSMakeRect(*frame))
        view.setFont_(AK.NSFont.systemFontOfSize_weight_(size, weight))
        view.setTextColor_(AK.NSColor.secondaryLabelColor() if secondary else AK.NSColor.labelColor())
        parent.addSubview_(view)
        return view

    def separator(y):
        line = AK.NSBox.alloc().initWithFrame_(AK.NSMakeRect(24, y, width - 48, 1))
        line.setBoxType_(AK.NSBoxSeparator)
        content.addSubview_(line)

    icon = AK.NSImageView.alloc().initWithFrame_(AK.NSMakeRect(24, height - 53, 26, 26))
    icon.setImage_(AK.NSImage.imageWithSystemSymbolName_accessibilityDescription_("keyboard", None))
    icon.setContentTintColor_(AK.NSColor.secondaryLabelColor())
    content.addSubview_(icon)
    label(content, "Keyboard shortcuts", (64, height - 53, width - 88, 26),
          size=18, weight=AK.NSFontWeightMedium)

    key_font = AK.NSFont.systemFontOfSize_weight_(12.0, AK.NSFontWeightMedium)
    top = height - 78
    for index, (action, hint, keys) in enumerate(DICTATION_SHORTCUT_ROWS):
        row_height = 66 if hint else 50
        label(content, action, (24, top - 26, 270, 21), weight=AK.NSFontWeightMedium)
        if hint:
            label(content, hint, (24, top - 46, 270, 18), size=12, secondary=True)
        right = width - 24
        for key_index, key in enumerate(reversed(keys)):
            measured = AK.NSString.stringWithString_(key).sizeWithAttributes_({AK.NSFontAttributeName: key_font})
            key_width = max(28, round(measured.width + 18))
            right -= key_width
            cap = AK.NSBox.alloc().initWithFrame_(AK.NSMakeRect(right, top - 36, key_width, 28))
            cap.setBoxType_(AK.NSBoxCustom)
            cap.setTitlePosition_(AK.NSNoTitle)
            cap.setBorderType_(AK.NSLineBorder)
            cap.setBorderWidth_(1)
            cap.setCornerRadius_(5)
            cap.setFillColor_(AK.NSColor.controlBackgroundColor())
            cap.setBorderColor_(AK.NSColor.separatorColor())
            cap.setContentViewMargins_(AK.NSMakeSize(0, 0))
            cap_content = cap.contentView()
            bounds = cap_content.bounds()
            key_label = label(cap_content, key, (0, (bounds.size.height - 18) / 2, bounds.size.width, 18),
                              size=12, weight=AK.NSFontWeightMedium)
            key_label.setAlignment_(AK.NSTextAlignmentCenter)
            content.addSubview_(cap)
            if key_index < len(keys) - 1:
                right -= 20
                label(content, "+", (right + 4, top - 31, 12, 18), size=12, secondary=True)
        top -= row_height
        if index < len(DICTATION_SHORTCUT_ROWS) - 1:
            separator(top)

    separator(60)
    label(content, "Use the Command key shown.", (24, 21, 340, 18), size=12, secondary=True)
    done = AK.NSButton.alloc().initWithFrame_(AK.NSMakeRect(width - 108, 14, 84, 32))
    done.setTitle_("Done")
    done.setBezelStyle_(AK.NSBezelStyleRounded)
    done.setFont_(AK.NSFont.systemFontOfSize_(13))
    done.setTarget_(panel)
    done.setAction_("performClose:")
    done.setKeyEquivalent_("\r")
    content.addSubview_(done)
    panel.setDefaultButtonCell_(done.cell())
    panel.center()
    return panel


def show_dictation_shortcuts_help(*, fallback_alert=None, force_fallback=False):
    global _shortcuts_panel
    try:
        if force_fallback:
            raise RuntimeError("forced shortcuts help fallback")
        from AppKit import NSApplication

        if _shortcuts_panel is None:
            _shortcuts_panel = _build_shortcuts_panel()
        _shortcuts_panel.makeKeyAndOrderFront_(None)
        NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
        return _shortcuts_panel
    except Exception:
        if fallback_alert is not None:
            alert = dictation_shortcuts_help()
            return fallback_alert(alert["title"], alert["message"], ok=alert["ok"])
        raise
