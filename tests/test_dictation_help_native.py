"""Render the actual Shortcuts panel offscreen and check both macOS appearances."""

import os
from pathlib import Path
import sys
import unittest

from dictation_help import DICTATION_SHORTCUT_ROWS, _build_shortcuts_panel


@unittest.skipUnless(sys.platform == "darwin" and os.environ.get("LWHIS_NATIVE_UI_TESTS") == "1",
                     "native layout: run scripts/test_native_ui.sh tests.test_dictation_help_native")
class NativeDictationHelpTests(unittest.TestCase):
    def test_shortcuts_fit_in_both_appearances_with_readable_keycaps(self):
        import AppKit as AK

        AK.NSApplication.sharedApplication().setActivationPolicy_(AK.NSApplicationActivationPolicyProhibited)
        for name in (AK.NSAppearanceNameAqua, AK.NSAppearanceNameDarkAqua):
            with self.subTest(appearance=name):
                panel = _build_shortcuts_panel()
                try:
                    panel.setAppearance_(AK.NSAppearance.appearanceNamed_(name))
                    content = panel.contentView()
                    content.layoutSubtreeIfNeeded()
                    self.assertLessEqual(content.bounds().size.width, 560)
                    self.assertFalse(panel.isVisible())
                    self.assertFalse(panel.isFloatingPanel())
                    self.assertFalse(panel.isReleasedWhenClosed())
                    labels = []
                    def visit(view):
                        if isinstance(view, AK.NSTextField):
                            labels.append(view)
                        for child in view.subviews():
                            visit(child)
                    visit(content)
                    text = [label.stringValue() for label in labels]
                    for action, hint, keys in DICTATION_SHORTCUT_ROWS:
                        self.assertIn(action, text)
                        if hint:
                            self.assertIn(hint, text)
                        for key in keys:
                            self.assertIn(key, text)
                    self.assertIn("Left ⌘", text)
                    for label in labels:
                        measured = AK.NSString.stringWithString_(label.stringValue()).sizeWithAttributes_(
                            {AK.NSFontAttributeName: label.font()})
                        self.assertLessEqual(measured.width, label.bounds().size.width, label.stringValue())
                        self.assertLessEqual(measured.height, label.bounds().size.height, label.stringValue())
                        frame = label.convertRect_toView_(label.bounds(), content)
                        self.assertGreaterEqual(frame.origin.x, 0, label.stringValue())
                        self.assertGreaterEqual(frame.origin.y, 0, label.stringValue())
                        self.assertLessEqual(frame.origin.x + frame.size.width, content.bounds().size.width)
                        self.assertLessEqual(frame.origin.y + frame.size.height, content.bounds().size.height)
                    actions = [label for label in labels if label.stringValue() in {row[0] for row in DICTATION_SHORTCUT_ROWS}]
                    for action in actions:
                        action_frame = action.frame()
                        for cap in (view for view in content.subviews()
                                    if isinstance(view, AK.NSBox) and view.boxType() == AK.NSBoxCustom):
                            frame = cap.frame()
                            if frame.origin.y < action_frame.origin.y + action_frame.size.height < frame.origin.y + frame.size.height:
                                self.assertLess(action_frame.origin.x + action_frame.size.width, frame.origin.x)
                    done = next(view for view in content.subviews() if isinstance(view, AK.NSButton))
                    self.assertEqual(done.title(), "Done")
                    self.assertEqual(done.keyEquivalent(), "\r")
                    self.assertIs(done.target(), panel)
                    self.assertEqual(done.action(), "performClose:")
                    destination = os.environ.get("LWHIS_SHORTCUTS_PREVIEW_DIR")
                    if destination:
                        path = Path(destination)
                        path.mkdir(parents=True, exist_ok=True)
                        previous_appearance = AK.NSAppearance.currentAppearance()
                        AK.NSAppearance.setCurrentAppearance_(panel.effectiveAppearance())
                        try:
                            bitmap = content.bitmapImageRepForCachingDisplayInRect_(content.bounds())
                            content.cacheDisplayInRect_toBitmapImageRep_(content.bounds(), bitmap)
                            image = AK.NSImage.alloc().initWithSize_(content.bounds().size)
                            image.lockFocus()
                            try:
                                AK.NSColor.windowBackgroundColor().setFill()
                                AK.NSRectFill(content.bounds())
                                foreground = AK.NSImage.alloc().initWithSize_(content.bounds().size)
                                foreground.addRepresentation_(bitmap)
                                foreground.drawInRect_fromRect_operation_fraction_(
                                    content.bounds(), AK.NSZeroRect, AK.NSCompositingOperationSourceOver, 1.0)
                            finally:
                                image.unlockFocus()
                            rendered = AK.NSBitmapImageRep.imageRepWithData_(image.TIFFRepresentation())
                            data = rendered.representationUsingType_properties_(AK.NSBitmapImageFileTypePNG, {})
                        finally:
                            AK.NSAppearance.setCurrentAppearance_(previous_appearance)
                        self.assertTrue(data.writeToFile_atomically_(str(path / f"shortcuts-{name}.png"), True))
                    panel.cancelOperation_(None)
                    self.assertFalse(panel.isVisible())
                finally:
                    panel.close()
