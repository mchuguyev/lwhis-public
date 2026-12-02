"""Check real menu item state without opening a menu or changing the clipboard."""

import os
import sys
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock

from dictation_history import DictationHistoryEntry, history_item_title
from tests.test_dictation_session import app_method


@unittest.skipUnless(sys.platform == "darwin" and os.environ.get("LWHIS_NATIVE_UI_TESTS") == "1",
                     "native menu: run scripts/test_native_ui.sh tests.test_dictation_history_native")
class NativeDictationHistoryTests(unittest.TestCase):
    def test_disabled_empty_menu_and_ten_copy_actions_use_native_items(self):
        import AppKit
        import rumps

        AppKit.NSApplication.sharedApplication().setActivationPolicy_(AppKit.NSApplicationActivationPolicyProhibited)
        app = SimpleNamespace(_dictation_history=SimpleNamespace(snapshot=lambda: ()),
                              _copy_dictation_text=Mock())
        scope = {"rumps": rumps, "history_item_title": history_item_title}
        for name in ("_make_submenu", "_make_history_menu", "_refresh_history_menu"):
            setattr(app, name, MethodType(app_method(name, scope), app))
        menu = app._make_history_menu()
        self.assertFalse(menu._menuitem.isEnabled())
        entries = tuple(DictationHistoryEntry(str(index), 1700000000 + index,
                                             f"Text {index}.\n" + "A long dictation. " * 25)
                        for index in range(10))
        app._dictation_history.snapshot = lambda: entries
        app._refresh_history_menu()
        self.assertTrue(menu._menuitem.isEnabled())
        native = menu._menuitem.submenu()
        self.assertEqual(native.numberOfItems(), 12)
        self.assertFalse(native.itemAtIndex_(0).isEnabled())
        self.assertTrue(native.itemAtIndex_(1).isSeparatorItem())
        for index in range(10):
            item = native.itemAtIndex_(index + 2)
            self.assertTrue(item.isEnabled())
            self.assertEqual(item.title(), history_item_title(entries[index], index + 1))
            self.assertEqual(item.toolTip(), entries[index].text[:600])
            self.assertNotIn("\n", item.title())
        app._copy_dictation_text.assert_not_called()


if __name__ == "__main__":
    unittest.main()
