import unittest
from unittest.mock import Mock, call, patch

from pasteboard import (
    CLIPBOARD_SETTLE_SECONDS,
    PASTE_COMPLETION_WAIT_SECONDS,
    copy_text_to_clipboard,
    paste_completion_wait_seconds,
    paste_text,
    pasteboard_snapshot,
    post_paste_shortcut,
    restore_pasteboard_snapshot,
    ClipboardRestoreController,
)


class _RunResult:
    def __init__(self, stdout=b""):
        self.stdout = stdout


class _FakeReadablePasteboardItem:
    def __init__(self, payload):
        self.payload = dict(payload)

    def types(self):
        return list(self.payload)

    def dataForType_(self, type_name):
        return self.payload.get(type_name)


class _FakeWritablePasteboardItem:
    def __init__(self):
        self.payload = {}

    def setData_forType_(self, data, type_name):
        self.payload[type_name] = data
        return True


class _FakePasteboard:
    def __init__(self, items=()):
        self.items = list(items)
        self.cleared = False
        self.written = []

    def pasteboardItems(self):
        return list(self.items)

    def clearContents(self):
        self.cleared = True

    def writeObjects_(self, items):
        self.written = [dict(item.payload) for item in items]
        return True


class PasteboardTests(unittest.TestCase):
    def setUp(self):
        self.count = self.enterContext(patch("pasteboard.pasteboard_change_count", return_value=0))
        self.enterContext(patch("pasteboard._CLIPBOARD_RESTORE", ClipboardRestoreController()))

    def test_delayed_restore_preserves_new_user_copy(self):
        clipboard, callbacks = self._clipboard_fixture()
        self._paste("dictation", clipboard, callbacks)
        clipboard["value"] = "user copy"
        clipboard["count"] += 1
        callbacks[0]()
        self.assertEqual(clipboard["value"], "user copy")

    def test_clipboard_change_before_shortcut_does_not_paste_unrelated_text(self):
        from unittest.mock import Mock
        posted = Mock()
        callbacks = []
        self.count.side_effect = [0, 1, 2, 2]
        self.assertFalse(paste_text(
            "dictation", run=Mock(), sleep=lambda _: None,
            is_accessibility_trusted=lambda: True, post_paste_shortcut=posted,
            snapshot_clipboard=lambda: (), restore_clipboard=lambda value: callbacks.append(value),
        ))
        posted.assert_not_called()
        self.assertEqual(callbacks, [])

    def test_overlapping_pastes_restore_original_not_previous_dictation(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                clipboard, callbacks = self._clipboard_fixture()
                self._paste("first dictation", clipboard, callbacks)
                self._paste("second dictation", clipboard, callbacks)
                for callback in reversed(callbacks) if reverse else callbacks:
                    callback()
                self.assertEqual(clipboard["value"], "original")

    def test_user_copy_between_pastes_becomes_new_restore_snapshot(self):
        clipboard, callbacks = self._clipboard_fixture()
        self._paste("first dictation", clipboard, callbacks)
        clipboard.update(value="user copy", count=clipboard["count"] + 1)
        self._paste("second dictation", clipboard, callbacks)
        for callback in callbacks:
            callback()
        self.assertEqual(clipboard["value"], "user copy")

    def test_failed_second_paste_restores_original_and_invalidates_old_timer(self):
        clipboard, callbacks = self._clipboard_fixture()
        self._paste("first", clipboard, callbacks)
        self.assertFalse(self._paste("second", clipboard, callbacks, post=lambda: False))
        self.assertEqual(clipboard["value"], "original")
        clipboard.update(value="later user copy", count=clipboard["count"] + 1)
        callbacks[0]()
        self.assertEqual(clipboard["value"], "later user copy")

    def _clipboard_fixture(self):
        return {"value": "original", "count": 0, "controller": ClipboardRestoreController()}, []

    def _paste(self, text, clipboard, callbacks, *, post=lambda: True, **overrides):
        def write(value):
            clipboard.update(value=value, count=clipboard["count"] + 1)
            return True

        options = dict(run=lambda command, **kwargs: write(kwargs["input"].decode()),
            sleep=lambda _: None, is_accessibility_trusted=lambda: True,
            post_paste_shortcut=post, snapshot_clipboard=lambda: clipboard["value"],
            restore_clipboard=write, clipboard_change_count=lambda: clipboard["count"],
            restore_controller=clipboard["controller"], wait_for_clipboard_restore=False,
            schedule_restore=lambda delay, callback: callbacks.append(callback),
        )
        options.update(overrides)
        return paste_text(text, **options)

    def test_persistent_paste_cancels_pending_restore_and_becomes_next_original(self):
        clipboard, callbacks = self._clipboard_fixture()
        self._paste("previous dictation", clipboard, callbacks)
        snapshots, restores, sleeps = Mock(), Mock(), Mock()
        posted = []
        self.assertTrue(self._paste(
            "Last Dictation", clipboard, callbacks,
            restore_clipboard_after_paste=False, sleep=sleeps,
            snapshot_clipboard=snapshots, restore_clipboard=restores,
            post=lambda: posted.append(clipboard["value"]) or True,
        ))
        self.assertEqual(posted, ["Last Dictation"])
        self.assertEqual(len(callbacks), 1)
        callbacks[0]()
        self.assertEqual(clipboard["value"], "Last Dictation")
        snapshots.assert_not_called()
        restores.assert_not_called()
        sleeps.assert_called_once_with(CLIPBOARD_SETTLE_SECONDS)
        self._paste("next dictation", clipboard, callbacks)
        callbacks[-1]()
        self.assertEqual(clipboard["value"], "Last Dictation")

    def test_failed_persistent_post_leaves_last_dictation_for_manual_paste(self):
        clipboard, callbacks = self._clipboard_fixture()
        self.assertFalse(self._paste(
            "Last Dictation", clipboard, callbacks,
            restore_clipboard_after_paste=False, post=lambda: False,
        ))
        self.assertEqual(clipboard["value"], "Last Dictation")
        self.assertEqual(callbacks, [])

    def test_failed_persistent_copy_preserves_previous_restore(self):
        clipboard, callbacks = self._clipboard_fixture()
        self._paste("previous dictation", clipboard, callbacks)
        self.assertFalse(self._paste(
            "Last Dictation", clipboard, callbacks, restore_clipboard_after_paste=False,
            run=Mock(side_effect=OSError("copy unavailable")),
        ))
        callbacks[0]()
        self.assertEqual(clipboard["value"], "original")

    def test_persistent_paste_skips_post_on_user_copy_or_shutdown_during_settle(self):
        for user_copy in (False, True):
            with self.subTest(user_copy=user_copy):
                clipboard, callbacks = self._clipboard_fixture()
                allowed = [True]
                def settle(_):
                    if user_copy:
                        clipboard.update(value="user copy", count=clipboard["count"] + 1)
                    else:
                        allowed[0] = False
                posted = Mock()
                self.assertFalse(self._paste(
                    "Last Dictation", clipboard, callbacks, restore_clipboard_after_paste=False,
                    can_paste=lambda: allowed[0], sleep=settle, post=posted,
                ))
                posted.assert_not_called()
                self.assertEqual(clipboard["value"], "user copy" if user_copy else "Last Dictation")
                self.assertEqual(callbacks, [])

    def test_persistent_paste_does_not_touch_clipboard_without_permission_or_after_shutdown(self):
        for permission in (False, True):
            clipboard, callbacks = self._clipboard_fixture()
            copy, posted = Mock(), Mock()
            self.assertFalse(self._paste(
                "Last Dictation", clipboard, callbacks, restore_clipboard_after_paste=False,
                is_accessibility_trusted=lambda: permission, request_accessibility=Mock(),
                can_paste=lambda: False, run=copy, post=posted,
            ))
            copy.assert_not_called()
            posted.assert_not_called()

    def test_synthetic_paste_tags_both_events_without_changing_normal_paste(self):
        for tag in (None, 0x4C574850):
            api = Mock()
            api.CGEventCreateKeyboardEvent.side_effect = [101, 102]
            with patch("pasteboard._application_services", return_value=api), \
                    patch("pasteboard._core_foundation"), patch("pasteboard._release") as release:
                self.assertTrue(post_paste_shortcut(sleep=Mock(), event_tag=tag))
            self.assertEqual(api.CGEventPost.call_args_list, [call(0, 101), call(0, 102)])
            self.assertEqual(api.CGEventSetFlags.call_args_list, [call(101, 1 << 20), call(102, 1 << 20)])
            self.assertEqual(release.call_args_list, [call(101), call(102)])
            self.assertEqual(api.CGEventSetIntegerValueField.call_args_list,
                             [] if tag is None else [call(101, 42, tag), call(102, 42, tag)])

    def test_copy_text_to_clipboard_copies_utf8_text(self):
        events = []

        def run(command, **kwargs):
            events.append((tuple(command), kwargs.get("input")))
            return _RunResult()

        self.assertTrue(copy_text_to_clipboard("hello", run))
        self.assertEqual(events, [(("pbcopy",), b"hello")])

    def test_pasteboard_snapshot_preserves_each_item_type_payload(self):
        pasteboard = _FakePasteboard([
            _FakeReadablePasteboardItem({
                "public.png": b"png-data",
                "public.tiff": b"tiff-data",
            }),
            _FakeReadablePasteboardItem({
                "public.utf8-plain-text": b"hello",
            }),
        ])

        snapshot = pasteboard_snapshot(pasteboard=pasteboard)
        ok = restore_pasteboard_snapshot(
            snapshot,
            pasteboard=pasteboard,
            item_factory=_FakeWritablePasteboardItem,
        )

        self.assertTrue(ok)
        self.assertTrue(pasteboard.cleared)
        self.assertEqual(
            pasteboard.written,
            [
                {
                    "public.png": b"png-data",
                    "public.tiff": b"tiff-data",
                },
                {
                    "public.utf8-plain-text": b"hello",
                },
            ],
        )

    def test_successful_paste_attempt_restores_original_clipboard_snapshot(self):
        events = []
        snapshot = object()

        def run(command, **kwargs):
            events.append((tuple(command), kwargs.get("input")))
            return _RunResult()

        ok = paste_text(
            "new transcript",
            run=run,
            sleep=lambda seconds: events.append(("sleep", seconds)),
            is_accessibility_trusted=lambda: True,
            post_paste_shortcut=lambda: events.append(("post", None)) or True,
            snapshot_clipboard=lambda: events.append(("snapshot", None)) or snapshot,
            restore_clipboard=lambda value: events.append(("restore", value)) or True,
        )

        self.assertTrue(ok)
        self.assertIn((("pbcopy",), b"new transcript"), events)
        self.assertIn(("sleep", CLIPBOARD_SETTLE_SECONDS), events)
        self.assertIn(("sleep", paste_completion_wait_seconds("new transcript")), events)
        self.assertIn(("restore", snapshot), events)

    def test_successful_paste_can_defer_clipboard_restore_without_blocking(self):
        events = []
        snapshot = object()
        scheduled = []

        def run(command, **kwargs):
            events.append((tuple(command), kwargs.get("input")))
            return _RunResult()

        def schedule(delay_seconds, callback):
            events.append(("schedule", delay_seconds))
            scheduled.append(callback)

        ok = paste_text(
            "new transcript",
            run=run,
            sleep=lambda seconds: events.append(("sleep", seconds)),
            log=events.append,
            is_accessibility_trusted=lambda: True,
            post_paste_shortcut=lambda: events.append(("post", None)) or True,
            snapshot_clipboard=lambda: events.append(("snapshot", None)) or snapshot,
            restore_clipboard=lambda value: events.append(("restore", value)) or True,
            wait_for_clipboard_restore=False,
            schedule_restore=schedule,
        )

        self.assertTrue(ok)
        self.assertIn((("pbcopy",), b"new transcript"), events)
        self.assertIn(("sleep", CLIPBOARD_SETTLE_SECONDS), events)
        self.assertNotIn(("sleep", PASTE_COMPLETION_WAIT_SECONDS), events)
        self.assertIn("[insert] paste shortcut posted", events)
        self.assertIn(("schedule", paste_completion_wait_seconds("new transcript")), events)
        self.assertNotIn(("restore", snapshot), events)
        self.assertNotIn("[insert] paste shortcut posted; clipboard restored", events)

        scheduled[0]()

        self.assertIn(("restore", snapshot), events)
        self.assertIn("[insert] paste shortcut posted; clipboard restored", events)

    def test_completion_wait_scales_for_text_length(self):
        self.assertAlmostEqual(paste_completion_wait_seconds("x" * 10), 0.36)
        self.assertAlmostEqual(paste_completion_wait_seconds("x" * 1200), 1.55)
        self.assertEqual(paste_completion_wait_seconds("x" * 5000), 4.0)

    def test_failed_paste_shortcut_restores_original_clipboard_snapshot(self):
        events = []
        logs = []
        snapshot = object()

        def run(command, **kwargs):
            events.append((tuple(command), kwargs.get("input")))
            return _RunResult()

        ok = paste_text(
            "new transcript",
            run=run,
            sleep=lambda seconds: events.append(("sleep", seconds)),
            log=logs.append,
            is_accessibility_trusted=lambda: True,
            post_paste_shortcut=lambda: False,
            snapshot_clipboard=lambda: events.append(("snapshot", None)) or snapshot,
            restore_clipboard=lambda value: events.append(("restore", value)) or True,
        )

        self.assertFalse(ok)
        self.assertIn((("pbcopy",), b"new transcript"), events)
        self.assertIn(("restore", snapshot), events)
        self.assertIn("[insert] paste shortcut could not be posted; clipboard restore attempted", logs)

    def test_missing_accessibility_keeps_clipboard_unchanged(self):
        events = []
        requests = []
        logs = []

        def run(command, **kwargs):
            events.append((tuple(command), kwargs.get("input")))
            return _RunResult()

        ok = paste_text(
            "new transcript",
            run=run,
            log=logs.append,
            is_accessibility_trusted=lambda: False,
            request_accessibility=lambda **kwargs: requests.append(kwargs),
        )

        self.assertFalse(ok)
        self.assertEqual(requests, [{"prompt": True}])
        self.assertEqual(events, [])
        self.assertIn(
            "[insert] accessibility permission is missing; clipboard was not changed",
            logs,
        )

    def test_clipboard_copy_failure_reports_failure(self):
        logs = []

        def run(command, **kwargs):
            raise RuntimeError("pbcopy failed")

        ok = paste_text(
            "new transcript",
            run=run,
            log=logs.append,
            is_accessibility_trusted=lambda: True,
            snapshot_clipboard=lambda: (),
            restore_clipboard=lambda snapshot: True,
        )

        self.assertFalse(ok)
        self.assertIn("[insert] clipboard copy failed: pbcopy failed", logs)


if __name__ == "__main__":
    unittest.main()
