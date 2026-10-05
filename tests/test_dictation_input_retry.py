import threading
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from dictation_input import input_identity, resolve_input_identity
from dictation_session import DictationSessionController
from tests.test_dictation_session import app_method


class DictationInputIdentityTests(unittest.TestCase):
    def device(self, name):
        return {"name": name, "hostapi_name": "Core Audio", "max_input_channels": 1}

    def test_reordered_input_keeps_identity_and_missing_or_ambiguous_inputs_fail_closed(self):
        chosen, other = self.device("USB Microphone"), self.device("Built-in Microphone")
        identity = input_identity(chosen)
        self.assertEqual(resolve_input_identity([other, chosen], identity), 1)
        self.assertIsNone(resolve_input_identity([other], identity))
        self.assertIsNone(resolve_input_identity([chosen, chosen], identity))
        self.assertIsNone(resolve_input_identity([{**chosen, "max_input_channels": 0}], identity))
        self.assertIsNone(resolve_input_identity([{**chosen, "hostapi_name": "Other"}], identity))

    def test_startup_resolves_saved_identity_instead_of_saved_index(self):
        chosen, other = self.device("USB Microphone"), self.device("Built-in Microphone")
        app = SimpleNamespace()
        settings = {"dictation_input_index": 0, "dictation_input_device": input_identity(chosen)}
        self.assertEqual(app_method("_initial_dictation_input_index")(app, [other, chosen], settings), 1)
        self.assertIsNone(app_method("_initial_dictation_input_index")(app, [other], settings))

    def test_worker_rechecks_identity_at_capture_without_a_parent_query(self):
        import dictation_capture_worker as worker
        chosen, other = self.device("USB Microphone"), self.device("Built-in Microphone")
        args = SimpleNamespace(sample_rate=16000, channels=1, device=0, device_identity=input_identity(chosen))
        with patch.object(worker, "_input_devices", return_value=[other, chosen]), \
                patch.object(worker.sd, "check_input_settings") as check, patch.object(worker, "_emit") as emit:
            self.assertEqual(worker._capture_kwargs(args)["device"], 1)
            self.assertEqual(check.call_args.kwargs["device"], 1)
        with patch.object(worker, "_input_devices", return_value=[other]), patch.object(worker, "_emit") as emit:
            self.assertNotIn("device", worker._capture_kwargs(args))
            self.assertEqual(emit.call_args.args[0], "device_settings_fallback")

    def test_default_input_does_not_add_any_device_query(self):
        import dictation_capture_worker as worker
        args = SimpleNamespace(sample_rate=16000, channels=1, device=None, device_identity=None)
        with patch.object(worker, "_input_devices", side_effect=AssertionError("extra query")):
            self.assertNotIn("device", worker._capture_kwargs(args))

    def test_readiness_does_not_claim_default_is_the_missing_selected_microphone(self):
        from dictation_readiness import input_readiness
        selected = input_identity(self.device("USB Microphone"))
        payload = {"devices": [self.device("Built-in Microphone")], "default_input": 0}
        self.assertEqual(input_readiness(payload, None, selected).state, "Unavailable")


class RetryLastDictationTests(unittest.TestCase):
    def app(self):
        app = SimpleNamespace(_recording=False, _processing=False, _shutdown_requested=False,
                              _dictation_control_lock=threading.RLock(), _dictation_capture_generation=1,
                              _dictation_session=DictationSessionController(), _transcribe=Mock(),
                              _dictation_feedback=Mock(), _report_dictation_issue=Mock(),
                              _last_dictation_store=Mock())
        app._last_dictation_store.flush.return_value = True
        app._last_dictation_store.load_audio.return_value = (
            np.ones(16000, dtype=np.float32), 16000, {"language_mode": "english_russian"})
        app._retry_last_dictation = MethodType(app_method("_retry_last_dictation", {"SAMPLE_RATE": 16000}), app)
        return app

    def test_retry_reuses_saved_audio_and_language_and_blocks_new_recordings(self):
        app = self.app()
        threads = []
        thread_factory = lambda **kwargs: threads.append(kwargs) or Mock()
        app_method("_on_retry_last_dictation", {"threading": SimpleNamespace(Thread=thread_factory)})(app, None)
        self.assertTrue(app._processing)
        self.assertIsNone(app._dictation_session.start_capture())
        threads[0]["target"](*threads[0]["args"])
        self.assertEqual(app._transcribe.call_args.kwargs["language_mode"], "english_russian")
        self.assertEqual(len(app._transcribe.call_args.kwargs["frames"][0]), 16000)

    def test_cancelled_retry_does_not_transcribe_or_report_stale_errors(self):
        app = self.app()
        token = app._dictation_session.start_capture()
        app._last_dictation_store.load_audio.side_effect = lambda: (
            app._dictation_session.invalidate() or np.ones(16000), 16000, {})
        app._retry_last_dictation(token)
        app._transcribe.assert_not_called()
        app._report_dictation_issue.assert_not_called()

    def test_unreadable_archive_or_pending_save_is_reported_without_losing_saved_audio(self):
        for pending in (False, True):
            app = self.app()
            app._last_dictation_store.flush.return_value = not pending
            app._last_dictation_store.load_audio.side_effect = ValueError("Saved audio is invalid")
            token = app._dictation_session.start_capture()
            app._processing = True
            app._retry_last_dictation(token)
            self.assertFalse(app._processing)
            self.assertEqual(app._dictation_session.state, "idle")
            app._transcribe.assert_not_called()
            app._last_dictation_store.save_async.assert_not_called()
            app._report_dictation_issue.assert_called_once()
