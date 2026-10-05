from pathlib import Path
import tempfile
import time
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import dictation_readiness as readiness
from tests.test_dictation_session import app_method
from tests.test_last_dictation_wiring import MenuItem


class DictationReadinessTests(unittest.TestCase):
    def probes(self):
        identity = {"build_id": "1" * 64, "contract_id": "2" * 64, "protocol_version": 1}
        client = Mock()
        client.health.return_value = {"status": "ok", "runtime": identity,
                                      "scheduler": {"running": False, "pending": 0, "closed": False}}
        return dict(app_root=Path(__file__).resolve().parents[1], running_identity=identity,
                    model_repo="model-repo", input_index=None, worker_command=["worker"],
                    microphone_check=Mock(return_value=3), paste_check=Mock(return_value=True),
                    model_check=Mock(return_value=True), device_query=Mock(return_value={
                        "devices": [{"name": "Microphone", "max_input_channels": 1}], "default_input": 0}),
                    identity_reader=Mock(return_value=identity), client_factory=Mock(return_value=client))

    def collect(self, probes):
        with patch.dict("os.environ", {"LWHIS_ASR_DISABLE_SERVER": "0"}):
            return {item.name: item for item in readiness.collect_readiness(**probes)}

    def test_passive_checks_do_not_transcribe_unload_or_change_clipboard(self):
        probes = self.probes()
        items = self.collect(probes)
        self.assertEqual(tuple(items), readiness.READINESS_KEYS)
        self.assertEqual(items["ASR"].state, "Compatible")
        self.assertEqual(items["Build"].state, "1" * 12)
        client = probes["client_factory"].return_value
        self.assertEqual([call[0] for call in client.mock_calls], ["health", "close"])
        probes["device_query"].assert_called_once_with(
            command=["worker"], timeout_seconds=2, include_default_input=True)

    def test_each_probe_failure_is_isolated(self):
        probes = self.probes()
        probes["microphone_check"].side_effect = RuntimeError("framework unavailable")
        probes["device_query"].side_effect = TimeoutError("device timeout")
        probes["model_check"].side_effect = ValueError("invalid cache")
        items = self.collect(probes)
        self.assertEqual([items[k].state for k in ("Microphone", "Input", "Model")], ["Unknown"] * 3)
        self.assertEqual(items["Paste"].state, "Allowed")
        self.assertEqual(items["ASR"].state, "Compatible")

    def test_missing_permissions_and_model_have_actions(self):
        probes = self.probes()
        probes["microphone_check"].return_value = 2
        probes["paste_check"].return_value = False
        probes["model_check"].return_value = False
        items = self.collect(probes)
        self.assertIn("System Settings", items["Microphone"].detail)
        self.assertIn("Accessibility Permission", items["Paste"].detail)
        self.assertEqual(items["Model"].state, "Not cached")

    def test_busy_server_does_not_look_broken(self):
        probes = self.probes()
        probes["client_factory"].return_value.health.return_value["scheduler"]["running"] = True
        self.assertEqual(self.collect(probes)["ASR"].state, "Compatible, busy")

    def test_unknown_and_unreachable_servers_are_distinct(self):
        probes = self.probes()
        client = probes["client_factory"].return_value
        client.health.return_value = {"status": "ok"}
        self.assertEqual(self.collect(probes)["ASR"].state, "Unknown")
        client.health.side_effect = readiness.ASRClientError("offline")
        self.assertEqual(self.collect(probes)["ASR"].state, "Unavailable")
        self.assertEqual(client.close.call_count, 2)

    def test_local_mode_does_not_probe_shared_server(self):
        probes = self.probes()
        with patch.dict("os.environ", {"LWHIS_ASR_DISABLE_SERVER": "1"}):
            items = {item.name: item for item in readiness.collect_readiness(**probes)}
        self.assertEqual(items["ASR"].state, "Local mode")
        probes["client_factory"].assert_not_called()

    def test_changed_app_sources_require_restart(self):
        probes = self.probes()
        probes["identity_reader"].return_value = {**probes["running_identity"], "build_id": "new-build"}
        items = self.collect(probes)
        self.assertEqual(items["Build"].state, "Restart needed")
        self.assertEqual(items["ASR"].state, "Restart")

    def test_unknown_startup_build_cannot_claim_ready(self):
        probes = self.probes()
        probes["running_identity"] = None
        items = self.collect(probes)
        self.assertEqual(items["Build"].state, "Unknown")
        self.assertEqual(items["ASR"].state, "Unknown")

    def test_default_and_removed_inputs_are_checked_without_recording(self):
        payload = {"devices": [{"name": "Mic", "max_input_channels": 1}], "default_input": 0}
        self.assertEqual(readiness.input_readiness(payload, None).state, "Available")
        for index in (-1, 7, "0"):
            self.assertEqual(readiness.input_readiness(payload, index).state, "Unavailable")
        payload["default_input"] = -1
        self.assertEqual(readiness.input_readiness(payload, None).state, "Unavailable")

    def test_model_probe_accepts_both_weight_formats_without_network(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "config.json").write_text("{}")
            for name in ("weights.npz", "weights.safetensors"):
                with self.subTest(name=name):
                    weights = root / name
                    weights.write_bytes(b"cached weights")
                    with patch("huggingface_hub.try_to_load_from_cache", side_effect=lambda repo, file: str(root / file)):
                        self.assertTrue(readiness.model_is_cached("repo"))
                        weights.unlink()
                        self.assertFalse(readiness.model_is_cached("repo"))


class DictationReadinessWiringTests(unittest.TestCase):
    def setup_app(self):
        workers, posted = [], []
        collect = Mock(return_value=(readiness.ReadinessItem("ASR", "Compatible", "Matched"),))
        scope = {"APP_DIR": Path("/source"), "MODELS": {"turbo": "repo"},
                 "collect_readiness": collect, "readiness_details": readiness.readiness_details,
                 "time": time, "on_main_thread": posted.append,
                 "threading": SimpleNamespace(Thread=lambda **kwargs: SimpleNamespace(
                     start=lambda: workers.append(kwargs["target"]))) }
        app = SimpleNamespace(_readiness_running=False, _recording=False, _processing=False,
                              _shutdown_requested=False, _dictation_model_key="turbo", _dictation_input_index=None,
                              _dictation_capture_generation=1, _runtime_identity={}, _readiness_items=(),
                              _dictation_capture_worker_command=lambda: ["worker"],
                              _refresh_readiness_menu=Mock(), _log=Mock())
        for name in ("_current_readiness_context", "_on_check_readiness"):
            setattr(app, name, MethodType(app_method(name, scope), app))
        return app, workers, posted, collect

    def test_callback_returns_before_probes_and_prevents_duplicate_checks(self):
        app, workers, posted, collect = self.setup_app()
        app._on_check_readiness(None)
        collect.assert_not_called()
        app._on_check_readiness(None)
        self.assertEqual(len(workers), 1)
        workers[0]()
        self.assertTrue(app._readiness_running)
        self.assertEqual(app._readiness_items, ())
        posted[0]()
        self.assertFalse(app._readiness_running)
        self.assertEqual(app._readiness_items, collect.return_value)

    def test_busy_app_never_starts_check(self):
        for flag in ("_recording", "_processing", "_shutdown_requested"):
            app, workers, _, _ = self.setup_app()
            setattr(app, flag, True)
            app._on_check_readiness(None)
            self.assertEqual(workers, [])

    def test_capture_settings_change_or_shutdown_discards_late_results(self):
        for attribute, value in (("_dictation_capture_generation", 2), ("_dictation_input_index", 1),
                                 ("_dictation_model_key", "large-v3"), ("_shutdown_requested", True)):
            app, workers, posted, _ = self.setup_app()
            app._on_check_readiness(None)
            workers[0]()
            setattr(app, attribute, value)
            posted[0]()
            self.assertFalse(app._readiness_running)
            self.assertEqual(app._readiness_items, ())

    def test_menu_refresh_is_cached_and_settings_changes_invalidate_details(self):
        app, _, _, _ = self.setup_app()
        def item(*args, **kwargs):
            result = MenuItem(*args, **kwargs)
            result._menuitem = Mock()
            return result
        scope = {"rumps": SimpleNamespace(MenuItem=item, separator=None), "READINESS_KEYS": readiness.READINESS_KEYS}
        app._readiness_context = ("turbo", None)
        app._readiness_stamp = "12:00:00"
        app._readiness_items = tuple(readiness.ReadinessItem(k, "OK", "Detail") for k in readiness.READINESS_KEYS)
        app._on_copy_readiness = Mock()
        for name in ("_make_submenu", "_make_readiness_menu", "_refresh_readiness_menu"):
            setattr(app, name, MethodType(app_method(name, scope), app))
        app._make_readiness_menu()
        app._refresh_readiness_menu()
        app._readiness_rows[0]._menuitem.setToolTip_.assert_called_once_with("Detail")
        app._dictation_input_index = 1
        app._refresh_readiness_menu()
        self.assertIsNone(app._readiness_copy_item.callback)
        self.assertEqual(app._readiness_rows[0].title, "Microphone: Not checked")
