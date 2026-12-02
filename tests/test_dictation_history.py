import json
from pathlib import Path
import tempfile
import threading
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from dictation_history import DictationHistoryEntry, DictationHistoryStore, history_item_title
from tests import test_dictation_session as sessions
from tests import test_last_dictation_wiring as wiring


class DictationHistoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.errors = Mock()
        self.store = DictationHistoryStore(root=self.root, on_error=self.errors)
        self.addCleanup(self.store.close)

    def test_fifo_keeps_ten_full_texts_across_restart_with_private_permissions(self):
        for number in range(14):
            self.store.append(f"Message {number}\nFull text is kept.", created_at=1700000000 + number)
        self.assertTrue(self.store.close())
        restored = DictationHistoryStore(root=self.root).snapshot()
        self.assertEqual([entry.text for entry in restored],
                         [f"Message {n}\nFull text is kept." for n in range(13, 3, -1)])
        self.assertEqual(len({entry.id for entry in restored}), 10)
        self.assertEqual(self.store.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(list(self.root.iterdir()), [self.store.path])

    def test_identical_dictations_are_separate_entries_and_empty_text_is_ignored(self):
        for text in ("Yes.", "", " \n", "Yes."):
            self.store.append(text)
        entries = self.store.snapshot()
        self.assertEqual([entry.text for entry in entries], ["Yes.", "Yes."])
        self.assertNotEqual(entries[0].id, entries[1].id)

    def test_slow_disk_does_not_block_append_or_drop_intermediate_dictations(self):
        entered, release = threading.Event(), threading.Event()
        original = self.store._write
        writes = []

        def write(entries):
            writes.append(entries)
            if len(writes) == 1:
                entered.set()
                release.wait(3)
            original(entries)

        with patch.object(self.store, "_write", side_effect=write):
            self.store.append("First")
            try:
                self.assertTrue(entered.wait(1))
                for number in range(12):
                    self.store.append(f"Queued {number}")
                self.assertEqual(len(self.store.snapshot()), 10)
                self.assertFalse(self.store.flush(timeout_seconds=0))
            finally:
                release.set()
            self.assertTrue(self.store.flush())
        self.assertEqual([entry.text for entry in DictationHistoryStore(root=self.root).snapshot()],
                         [f"Queued {n}" for n in range(11, 1, -1)])
        self.assertLess(len(writes), 13)

    def test_failed_save_keeps_previous_disk_snapshot_and_all_in_memory_text(self):
        self.store.append("Previous")
        self.assertTrue(self.store.flush())
        with patch.object(Path, "replace", side_effect=OSError("disk full")):
            self.store.append("Recoverable in memory")
            self.assertTrue(self.store.flush())
        self.errors.assert_called_once_with("disk full")
        self.assertEqual(DictationHistoryStore(root=self.root).snapshot()[0].text, "Previous")
        self.assertEqual(self.store.snapshot()[0].text, "Recoverable in memory")
        self.assertEqual(list(self.root.iterdir()), [self.store.path])
        self.store.append("Next")
        self.assertTrue(self.store.flush())
        self.assertEqual(len(DictationHistoryStore(root=self.root).snapshot()), 3)

    def test_menu_snapshot_never_reads_disk(self):
        self.store.append("Stored text")
        self.assertTrue(self.store.flush())
        with patch.object(Path, "read_text", side_effect=AssertionError("disk read in menu")):
            self.assertEqual(self.store.snapshot()[0].text, "Stored text")

    def test_corrupt_history_is_reported_without_destroying_file(self):
        for content in ("not json", "[]", '{"version": 2}',
                        '{"version": 1, "entries": [{"id": "x", "text": "ok", "created_at": null}]}'):
            self.store.path.write_text(content)
            errors = Mock()
            restored = DictationHistoryStore(root=self.root, on_error=errors)
            self.assertEqual(restored.snapshot(), ())
            errors.assert_called_once()
            restored.seed_existing("Do not overwrite corrupt history during startup")
            self.assertEqual(self.store.path.read_text(), content)

    def test_startup_seeds_only_accepted_legacy_text_once(self):
        for number, accepted in enumerate((True, False, True)):
            folder = self.root / "Recent Recordings" / f"case-{number}"
            folder.mkdir(parents=True)
            (folder / "metadata.json").write_text(json.dumps({
                "created_at": f"2026-01-01T12:00:0{number}+00:00",
                "primary": {"accepted": accepted, "clean_text": f"Legacy {number}"},
            }))
        self.store.seed_existing("Legacy 2")
        self.assertTrue(self.store.flush())
        self.assertEqual([entry.text for entry in self.store.snapshot()], ["Legacy 2", "Legacy 0"])
        restored = DictationHistoryStore(root=self.root)
        restored.seed_existing("Do not reimport on restart")
        self.assertEqual(restored.snapshot(), self.store.snapshot())

    def test_successful_fallback_and_failed_paste_are_imported(self):
        folder = self.root / "Recent Recordings" / "case"
        folder.mkdir(parents=True)
        (folder / "metadata.json").write_text(json.dumps({
            "created_at": "2026-01-01T12:00:00+00:00", "outcome": "error",
            "primary": {"accepted": False, "clean_text": "Rejected"},
            "fallback": {"accepted": True, "clean_text": "Recovered, but paste failed"},
        }))
        self.store.seed_existing("More recent text")
        self.assertEqual([entry.text for entry in self.store.snapshot()],
                         ["More recent text", "Recovered, but paste failed"])

    def test_close_flushes_and_prevents_late_writes(self):
        self.store.append("Final")
        self.assertTrue(self.store.close())
        self.assertEqual(DictationHistoryStore(root=self.root).snapshot()[0].text, "Final")
        with self.assertRaises(RuntimeError):
            self.store.append("Too late")


class DictationHistoryWiringTests(unittest.TestCase):
    def test_accepted_primary_and_fallback_are_saved_after_paste_and_hud(self):
        for retry in (False, True):
            for pasted in (False, True):
                events = []
                responses = [{"text": "Accepted text", "language": "en"}]
                if retry:
                    responses.insert(0, {"text": ".", "language": "en"})
                app, namespace = sessions.DictationSessionTests().short_app(Mock(side_effect=responses))
                app._insert.side_effect = lambda text: events.append("paste") or pasted
                app._dictation_feedback.hide_processing.side_effect = lambda **_: events.append("hide")
                app._remember_dictation.side_effect = lambda text: events.append("remember")
                token = app._dictation_session.start_capture()
                sessions.app_method("_transcribe", namespace)(app, session_token=token)
                app._remember_dictation.assert_called_once_with("Accepted text")
                index = events.index("paste")
                self.assertEqual(events[index:index + 3], ["paste", "hide", "remember"])

    def test_rejected_and_cancelled_results_do_not_displace_history(self):
        app, namespace = sessions.DictationSessionTests().long_app(
            Mock(return_value={"text": ".", "language": "en"}),
        )
        token = app._dictation_session.start_capture()
        sessions.app_method("_transcribe", namespace)(app, session_token=token)
        app._remember_dictation.assert_not_called()
        app._dictation_session.cancel(token)
        app._insert_then_hide_processing_hud("Late text", session_token=token)
        app._remember_dictation.assert_not_called()

    def test_paste_exception_still_preserves_accepted_text(self):
        app, namespace = sessions.DictationSessionTests().long_app(
            Mock(return_value={"text": "Accepted text", "language": "en"}),
        )
        app._insert.side_effect = RuntimeError("paste unavailable")
        token = app._dictation_session.start_capture()
        sessions.app_method("_transcribe", namespace)(app, session_token=token)
        app._remember_dictation.assert_called_once_with("Accepted text")

    def test_history_scheduling_error_is_nonmodal(self):
        app = SimpleNamespace(_dictation_history=Mock(), _report_dictation_issue=Mock())
        app._dictation_history.append.side_effect = OSError("cannot save")
        sessions.app_method("_remember_dictation")(app, "Text")
        app._report_dictation_issue.assert_called_once_with(
            "Dictation history not saved", "cannot save", show_hud=False,
        )

    def test_empty_submenu_is_disabled_and_refresh_copies_bound_full_text(self):
        app = wiring.DictationMenuLayoutTests().make_app("")
        app._copy_dictation_text = Mock()
        menu = app._make_history_menu()
        self.assertFalse(menu.enabled)
        self.assertEqual(menu.children, [])
        long_text = "First line.\n" + "Full text, never just a preview. " * 30
        first = DictationHistoryEntry("first", 1700000000, long_text)
        second = DictationHistoryEntry("second", 1700000001, "Another text")
        app._dictation_history.snapshot = lambda: (second, first)
        app._refresh_history_menu()
        self.assertTrue(menu.enabled)
        self.assertIsNone(menu.children[0].callback)
        self.assertFalse(menu.children[0].enabled)
        self.assertEqual(len(menu.children), 4)
        newer, older = menu.children[-2:]
        self.assertNotIn("\n", older.title)
        self.assertLess(len(older.title), 85)
        self.assertTrue(older.title.endswith("…"))
        older.callback(older)
        app._copy_dictation_text.assert_called_once_with(long_text)
        self.assertEqual(app._last_dictation_text, "")
        app._dictation_history.snapshot = lambda: (first,)
        app._refresh_history_menu()
        newer.callback(newer)
        app._copy_dictation_text.assert_called_with("Another text")

    def test_identical_text_and_timestamps_have_distinct_menu_titles(self):
        entry = DictationHistoryEntry("same", 1700000000, "Same words")
        self.assertNotEqual(history_item_title(entry, 1), history_item_title(entry, 2))


if __name__ == "__main__":
    unittest.main()
