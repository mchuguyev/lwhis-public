import ast
import os
from pathlib import Path
import threading
import time
import uuid
from dataclasses import replace
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import dictation_language
import dictation_processing_estimate
import dictation_queue_status
import dictation_quality
import dictation_issues
import dictation_input
from asr_audio_filter import asr_audio_trim_metadata
from dictation_debug import dictation_audio_quality_metrics, dictation_rejection_reason
from dictation_session import DictationSessionController


def app_method(name, namespace=None):
    tree = ast.parse((Path(__file__).resolve().parents[1] / "dictation_app.py").read_text())
    method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)
    scope = dict(vars(dictation_quality))
    scope.update({"uuid": uuid, "replace": replace})
    scope.update(vars(dictation_language))
    scope.update(vars(dictation_processing_estimate))
    scope.update(vars(dictation_queue_status))
    scope.update(vars(dictation_issues))
    scope.update(vars(dictation_input))
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                if isinstance(target, ast.Name) and target.id.startswith("DICTATION_SHORT_TRANSCRIBING_"):
                    scope[target.id] = ast.literal_eval(statement.value)
    scope.update(namespace or {})
    exec(compile(ast.Module(body=[method], type_ignores=[]), "dictation_app.py", "exec"), scope)
    return scope[name]


class DictationSessionTests(unittest.TestCase):
    def test_hud_estimate_does_not_probe_server_before_asr(self):
        estimate = Mock(return_value=object())
        app = SimpleNamespace(
            _dictation_model_loaded=threading.Event(),
            _dictation_warmup_started_at=None,
            _last_asr_completed_wall_time=None,
            _hud_rewarm_extra_seconds=18.0,
        )
        result = app_method("_current_rewarm_estimate", {
            "time": time,
            "estimated_dictation_rewarm_extra_seconds": estimate,
        })(app)
        self.assertIs(result, estimate.return_value)
        self.assertIsNone(estimate.call_args.kwargs["server_healthy"])

    def test_app_imports_quality_recovery_helpers(self):
        source = Path(__file__).resolve().parents[1] / "dictation_app.py"
        tree = ast.parse(source.read_text())
        imported = {
            alias.name
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "dictation_quality"
            for alias in node.names
        }
        self.assertIn("should_run_empty_quality_recovery", imported)
        self.assertIn("dictation_empty_quality_recovery_options", imported)
        self.assertIn("should_run_repetition_quality_recovery", imported)
        self.assertIn("dictation_repetition_recovery_options", imported)

    def short_app(self, decode):
        app, namespace = self._processing_app(decode)
        app._frames = [app._frames[0][:12000]]
        app._current_initial_prompt = lambda **kwargs: "Example domain terms."
        return app, namespace

    def long_app(self, decode):
        app, namespace = self._processing_app(decode)
        t = np.arange(16000 * 8, dtype=np.float32) / 16000.0
        app._frames = [(np.sin(2.0 * np.pi * 440.0 * t) * 0.04).reshape(-1, 1)]
        app._current_initial_prompt = lambda **kwargs: "Example domain terms."
        return app, namespace

    def test_trimmed_five_word_reply_uses_prepared_activity_in_fast_and_retry_paths(self):
        for retry in (False, True):
            with self.subTest(retry=retry):
                responses = [{"text": "Okay, please make these changes.", "language": "en"}]
                if retry:
                    responses.insert(0, {"text": ".", "language": "en"})
                decode = Mock(side_effect=responses)
                app, namespace = self._processing_app(decode)
                audio = np.zeros(43520, dtype=np.float32)
                t = np.arange(16000, dtype=np.float32) / 16000
                audio[16000:32000] = np.sin(2 * np.pi * 440 * t) * 0.015
                app._frames = [audio.reshape(-1, 1)]
                token = app._dictation_session.start_capture()
                app_method("_transcribe", namespace)(app, session_token=token)
                self.assertEqual(decode.call_count, 2 if retry else 1)
                self.assertEqual(len(decode.call_args.args[0].audio), 27200)
                app._insert.assert_called_once_with("Okay, please make these changes.")
                app._report_dictation_issue.assert_not_called()
                metrics = app._save_last_dictation.call_args.kwargs["asr_audio_metrics"]
                self.assertEqual(metrics["speech_activity_seconds"], 1.0)
                self.assertEqual(app._dictation_feedback.show_processing.call_count, 2 if retry else 1)
                if retry:
                    self.assertTrue(
                        app._dictation_feedback.show_processing.call_args.kwargs["second_attempt"]
                    )

    def test_rejected_subsecond_fast_result_gets_one_prompt_free_retry(self):
        for mode in (dictation_language.DICTATION_LANGUAGE_ENGLISH,
                     dictation_language.DICTATION_LANGUAGE_ENGLISH_RUSSIAN):
            with self.subTest(mode=mode):
                decode = Mock(side_effect=[{"text": ".", "language": "en"},
                                           {"text": "All right.", "language": "en"}])
                app, namespace = self.short_app(decode)
                token = app._dictation_session.start_capture()
                app_method("_transcribe", namespace)(app, session_token=token, language_mode=mode)
                self.assertEqual(decode.call_count, 2)
                first, retry = [call.args[0] for call in decode.call_args_list]
                self.assertEqual(first.initial_prompt, "Example domain terms.")
                self.assertFalse(first.options["word_timestamps"])
                self.assertIsNone(retry.initial_prompt)
                self.assertTrue(retry.options["word_timestamps"])
                self.assertEqual(retry.language, first.language)
                app._insert.assert_called_once_with("All right.")
                app._report_dictation_issue.assert_not_called()
                self.assertEqual(app._dictation_feedback.show_processing.call_count, 2)
                self.assertTrue(app._dictation_feedback.show_processing.call_args.kwargs["second_attempt"])
                diagnostic = app._save_recent_dictation.call_args.kwargs["record"]
                self.assertFalse(diagnostic["primary"]["accepted"])
                self.assertTrue(diagnostic["fallback"]["accepted"])
                self.assertFalse(diagnostic["primary"]["request_kwargs"]["word_timestamps"])
                self.assertTrue(diagnostic["fallback"]["request_kwargs"]["word_timestamps"])
                self.assertEqual(diagnostic["outcome"], "inserted")

    def test_recent_diagnostic_records_primary_rejection_after_processing(self):
        t = np.arange(4000, dtype=np.float32) / 16000
        audio = np.concatenate([
            (np.sin(2 * np.pi * 440 * t) * 0.04).astype(np.float32),
            np.zeros(8000, dtype=np.float32),
        ])
        prepared = dictation_quality.prepare_dictation_audio_for_asr(audio, sample_rate=16000)
        store = Mock()
        app = SimpleNamespace(_dictation_debug_capture=True, _recent_dictation_store=store, _log=Mock())
        record = {"primary": {
            "result": {"text": "One two three.", "language": "en"},
            "clean_text": "One two three.",
            "transcript_cleanup": {},
            "accepted": False,
        }, "fallback": None}
        save_recent = app_method("_save_recent_dictation", {
            "dictation_rejection_reason": dictation_rejection_reason,
            "SAMPLE_RATE": 16000,
        })
        save_recent(app, audio=audio, audio_preparation=prepared,
                    language_mode=dictation_language.DICTATION_LANGUAGE_ENGLISH, record=record)
        self.assertEqual(record["primary"]["rejection_reason"], "speech_activity_word_limit")
        store.save_async.assert_called_once_with(audio=audio, sample_rate=16000, metadata=record)
        self.assertIn("reason=speech_activity_word_limit", app._log.call_args.args[0])
        app._dictation_debug_capture = False
        store.reset_mock()
        save_recent(app, audio=audio, audio_preparation=prepared,
                    language_mode=dictation_language.DICTATION_LANGUAGE_ENGLISH, record=record)
        store.save_async.assert_not_called()

    def test_second_attempt_hud_request_precedes_retry_without_delaying_paste(self):
        events = []
        responses = iter([{"text": ".", "language": "en"},
                          {"text": "All right.", "language": "en"}])

        def decode(request):
            events.append("asr")
            return next(responses)

        app, namespace = self.short_app(decode)
        app._dictation_feedback.show_processing.side_effect = lambda **kwargs: events.append(
            "second_hud" if kwargs.get("second_attempt") else "first_hud"
        )
        app._insert.side_effect = lambda text: events.append("paste") or True
        app._save_recent_dictation.side_effect = lambda **kwargs: events.append("diagnostic")
        app._save_settings.side_effect = lambda: events.append("save")
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        self.assertEqual(events[:7], [
            "first_hud", "asr", "second_hud", "asr", "paste", "diagnostic", "save",
        ])
        self.assertEqual(app._processed_requests_total, 1)
        app._save_settings.assert_called_once()
        self.assertTrue(app._dictation_feedback.hide_processing.call_args.kwargs[
            "respect_second_attempt_minimum"
        ])

    def test_language_fallback_also_shows_second_attempt(self):
        first = {"text": "This sentence should be recovered.", "language": "uk"}
        second = {"text": "This sentence should be recovered.", "language": "en"}
        decode = Mock(side_effect=[first, second])
        app, namespace = self.long_app(decode)
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(
            app, session_token=token,
            language_mode=dictation_language.DICTATION_LANGUAGE_ENGLISH_RUSSIAN,
        )
        self.assertEqual(decode.call_count, 2)
        self.assertEqual(decode.call_args.args[0].language, "en")
        self.assertEqual(app._dictation_feedback.show_processing.call_count, 2)
        self.assertTrue(app._dictation_feedback.show_processing.call_args.kwargs["second_attempt"])
        app._insert.assert_called_once_with(second["text"])

    def test_successful_subsecond_fast_result_shows_hud_without_delaying_paste(self):
        events = []

        def decode(request):
            events.append("asr")
            return {"text": "All right.", "language": "en"}

        app, namespace = self.short_app(decode)
        app._dictation_feedback.show_processing.side_effect = lambda **kwargs: events.append("show")
        app._insert.side_effect = lambda text: events.append("paste") or True
        app._dictation_feedback.hide_processing.side_effect = lambda **kwargs: events.append("hide")
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        self.assertEqual(events[:5], ["hide", "show", "asr", "paste", "hide"])
        app._insert.assert_called_once_with("All right.")
        app._dictation_feedback.show_processing.assert_called_once_with(
            expected_seconds=1.0, animated=False, auto_hide_seconds=None,
            second_attempt=False,
        )
        namespace["threading"].Timer.assert_not_called()

    def test_short_transcribing_can_return_to_half_second_auto_hide(self):
        app, namespace = self.short_app(lambda request: {"text": "All right.", "language": "en"})
        namespace["DICTATION_SHORT_TRANSCRIBING_UNTIL_PASTE"] = False
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        self.assertEqual(
            app._dictation_feedback.show_processing.call_args.kwargs["auto_hide_seconds"],
            0.5,
        )
        app._insert.assert_called_once_with("All right.")

    def test_fast_response_before_status_check_pastes_without_transcribing_hud(self):
        events = []

        def decode(_request):
            events.append("asr")
            return {"text": "All right.", "language": "en"}

        app, namespace = self.short_app(decode)
        app._insert.side_effect = lambda text: events.append("paste") or True
        app._dictation_feedback.hide_processing.side_effect = lambda **kwargs: events.append("hide")
        namespace["start_request_queue_monitor"] = lambda request_id, **callbacks: threading.Event()
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        self.assertEqual(events[:4], ["hide", "asr", "paste", "hide"])
        app._dictation_feedback.show_processing.assert_not_called()
        self.assertEqual(app._processed_requests_total, 1)

    def test_unavailable_queue_monitor_keeps_hud_hidden_without_delaying_asr(self):
        events = []

        def decode(_request):
            events.append("asr")
            return {"text": "All right.", "language": "en"}

        app, namespace = self.short_app(decode)
        app._dictation_feedback.show_processing.side_effect = lambda **kwargs: events.append("transcribing")
        app._insert.side_effect = lambda text: events.append("paste") or True
        namespace["start_request_queue_monitor"] = lambda request_id, **callbacks: None
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        self.assertEqual(events[:2], ["asr", "paste"])
        app._dictation_feedback.show_processing.assert_not_called()

    def test_in_process_asr_shows_transcribing_without_queue_lookup(self):
        app, namespace = self.short_app(lambda request: {"text": "All right.", "language": "en"})
        namespace["start_request_queue_monitor"] = lambda request_id, **callbacks: None
        token = app._dictation_session.start_capture()
        with patch.dict(os.environ, {"LWHIS_ASR_DISABLE_SERVER": "1"}):
            app_method("_transcribe", namespace)(app, session_token=token)
        app._dictation_feedback.show_processing.assert_called_once()
        app._insert.assert_called_once_with("All right.")

    def test_queued_request_switches_back_to_transcribing_before_paste(self):
        events = []
        monitor_callbacks = []

        def decode(_request):
            callbacks = monitor_callbacks[-1]
            callbacks["on_queued"]()
            callbacks["on_running"]()
            events.append("asr_done")
            return {"text": "Ready now.", "language": "en"}

        app, namespace = self.long_app(decode)
        app._dictation_feedback.show_queuing.side_effect = lambda: events.append("queuing")
        app._dictation_feedback.show_processing.side_effect = lambda **kwargs: events.append(
            "transcribing"
        )
        app._insert.side_effect = lambda text: events.append("paste") or True
        app._dictation_feedback.hide_processing.side_effect = lambda **kwargs: events.append("hide")
        namespace["start_request_queue_monitor"] = lambda request_id, **callbacks: (
            monitor_callbacks.append(callbacks) or threading.Event()
        )
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        self.assertEqual(events[:6], [
            "hide", "queuing", "transcribing", "asr_done", "paste", "hide",
        ])
        monitor_callbacks[0]["on_queued"]()
        self.assertEqual(events.count("queuing"), 1)

    def test_queued_second_attempt_resumes_without_progress_bar(self):
        events = []
        responses = iter([{"text": ".", "language": "en"},
                          {"text": "All right.", "language": "en"}])
        monitor_callbacks = []

        def decode(_request):
            if len(monitor_callbacks) == 2:
                monitor_callbacks[-1]["on_queued"]()
                monitor_callbacks[-1]["on_running"]()
            return next(responses)

        app, namespace = self.short_app(decode)
        app._dictation_feedback.show_queuing.side_effect = lambda: events.append("queued")
        app._dictation_feedback.show_processing.side_effect = lambda **kwargs: events.append(
            "second_attempt" if kwargs.get("second_attempt") else "transcribing"
        )
        app._insert.side_effect = lambda text: events.append("paste") or True
        namespace["start_request_queue_monitor"] = lambda request_id, **callbacks: (
            monitor_callbacks.append(callbacks) or threading.Event()
        )
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        self.assertEqual(events, ["queued", "second_attempt", "paste"])
        app._dictation_feedback.show_queuing.assert_called_once()
        self.assertTrue(app._dictation_feedback.show_processing.call_args.kwargs["second_attempt"])
        self.assertFalse(app._dictation_feedback.show_processing.call_args.kwargs["animated"])

    def test_fast_second_attempt_pastes_without_waiting_for_status_or_hud(self):
        events = []
        first_checks = []
        responses = iter([{"text": ".", "language": "en"},
                          {"text": "All right.", "language": "en"}])
        app, namespace = self.short_app(lambda request: events.append("asr") or next(responses))
        app._insert.side_effect = lambda text: events.append("paste") or True
        def monitor(request_id, **callbacks):
            first_checks.append(callbacks["first_check_seconds"])
            return threading.Event()
        namespace["start_request_queue_monitor"] = monitor
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        self.assertEqual(first_checks, [0.1, 0.25])
        self.assertEqual(events, ["asr", "asr", "paste"])
        app._dictation_feedback.show_processing.assert_not_called()
        app._dictation_feedback.show_queuing.assert_not_called()

    def test_queued_short_request_keeps_static_hud_until_paste(self):
        callbacks = []

        def decode(_request):
            callbacks[0]["on_queued"]()
            callbacks[0]["on_running"]()
            return {"text": "All right.", "language": "en"}

        app, namespace = self.short_app(decode)
        namespace["start_request_queue_monitor"] = lambda request_id, **options: (
            callbacks.append(options) or threading.Event()
        )
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        app._dictation_feedback.show_processing.assert_called_once()
        running = app._dictation_feedback.show_processing.call_args
        self.assertIsNone(running.kwargs["auto_hide_seconds"])
        self.assertFalse(running.kwargs["animated"])
        app._insert.assert_called_once_with("All right.")

    def test_subsecond_retry_still_rejects_unreliable_text_and_keeps_audio(self):
        decode = Mock(return_value={"text": ".", "language": "en"})
        app, namespace = self.short_app(decode)
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        self.assertEqual(decode.call_count, 2)
        app._insert.assert_not_called()
        app._save_last_dictation.assert_called_once()
        app._report_dictation_issue.assert_not_called()
        app._dictation_feedback.show_unrecognized.assert_called_once()
        self.assertEqual(app._processed_requests_total, 0)
        app._save_settings.assert_not_called()

    def test_cancel_during_short_retry_never_inserts_or_replaces_last_dictation(self):
        app, namespace = self.short_app(None)
        calls = []
        def decode(request):
            calls.append(request)
            if len(calls) == 2:
                app._dictation_session.cancel(token)
                return {"text": "All right.", "language": "en"}
            return {"text": ".", "language": "en"}
        namespace["asr"].transcribe = decode
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        self.assertEqual(len(calls), 2)
        app._insert.assert_not_called()
        app._save_last_dictation.assert_not_called()
        app._dictation_feedback.show_unrecognized.assert_not_called()
        self.assertEqual(app._processed_requests_total, 0)

    def test_each_pasted_dictation_increments_persistent_count_once(self):
        app, namespace = self.short_app(lambda request: {"text": "All right.", "language": "en"})
        for _ in range(2):
            token = app._dictation_session.start_capture()
            app_method("_transcribe", namespace)(app, session_token=token)
        self.assertEqual(app._processed_requests_total, 2)
        self.assertEqual(app._save_settings.call_count, 2)

    def test_failed_paste_does_not_increment_count(self):
        app, namespace = self.short_app(lambda request: {"text": "All right.", "language": "en"})
        app._insert.return_value = False
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        app._insert.assert_called_once_with("All right.")
        self.assertEqual(app._processed_requests_total, 0)
        app._save_settings.assert_not_called()

    def test_long_pasted_dictation_increments_count(self):
        app, namespace = self.long_app(lambda request: {
            "text": "This longer recording is ready to paste.", "language": "en",
        })
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        app._insert.assert_called_once()
        self.assertEqual(app._processed_requests_total, 1)
        app._save_settings.assert_called_once()

    def test_subsecond_silence_is_not_retried(self):
        decode = Mock()
        app, namespace = self.short_app(decode)
        app._frames = [np.zeros((12000, 1), dtype=np.float32)]
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        decode.assert_not_called()
        app._dictation_feedback.show_no_speech.assert_called_once()
        app._report_dictation_issue.assert_not_called()

    def test_long_empty_quality_result_uses_conservative_recovery_and_pastes(self):
        recovered = {
            "text": "Recovery worked for this longer spoken phrase.",
            "language": "en",
            "segments": [{
                "text": "Recovery worked for this longer spoken phrase.",
                "start": 0.0, "end": 8.0, "no_speech_prob": 0.2,
            }],
        }
        decode = Mock(side_effect=[{"text": "", "segments": [], "language": "en"}, recovered])
        app, namespace = self.long_app(decode)
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        self.assertEqual(decode.call_count, 2)
        self.assertTrue(app._dictation_feedback.show_processing.call_args.kwargs["second_attempt"])
        primary, retry = [call.args[0] for call in decode.call_args_list]
        self.assertEqual(primary.initial_prompt, "Example domain terms.")
        self.assertTrue(primary.options["word_timestamps"])
        self.assertIsNone(retry.initial_prompt)
        self.assertEqual(retry.options["no_speech_threshold"], 0.9)
        self.assertFalse(retry.options["word_timestamps"])
        self.assertFalse(retry.options["condition_on_previous_text"])
        self.assertNotIn("hallucination_silence_threshold", retry.options)
        app._insert.assert_called_once_with(recovered["text"])
        app._report_dictation_issue.assert_not_called()
        app._dictation_feedback.show_unrecognized.assert_not_called()
        saved = app._save_last_dictation.call_args.kwargs
        self.assertTrue(saved["kept"])
        self.assertEqual(saved["fallback_metadata"]["fallback_reason"], "empty_quality")
        self.assertEqual(saved["transcribe_kwargs"]["no_speech_threshold"], 0.9)

    def test_long_empty_recovery_keeps_audio_and_reports_nonmodal_issue(self):
        decode = Mock(return_value={"text": "", "segments": [], "language": "ru"})
        app, namespace = self.long_app(decode)
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        self.assertEqual(decode.call_count, 2)
        app._insert.assert_not_called()
        saved = app._save_last_dictation.call_args.kwargs
        self.assertFalse(saved["kept"])
        self.assertEqual(saved["fallback_metadata"]["fallback_reason"], "empty_quality")
        app._report_dictation_issue.assert_called_once()
        self.assertEqual(app._report_dictation_issue.call_args.args[0], "No transcript returned")
        self.assertFalse(app._report_dictation_issue.call_args.kwargs["show_hud"])
        app._dictation_feedback.show_unrecognized.assert_called_once_with(auto_hide_seconds=2.0)

    def test_long_empty_recovery_does_not_paste_high_no_speech_result(self):
        rejected = {
            "text": "Unreliable words from background noise.", "language": "en",
            "segments": [{"text": "Unreliable words from background noise.",
                          "start": 0.0, "end": 8.0, "no_speech_prob": 0.85}],
        }
        decode = Mock(side_effect=[{"text": "", "segments": [], "language": "en"}, rejected])
        app, namespace = self.long_app(decode)
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        app._insert.assert_not_called()
        app._dictation_feedback.show_unrecognized.assert_called_once_with()

    def test_cancel_during_long_empty_recovery_prevents_late_paste(self):
        app, namespace = self.long_app(None)
        calls = []

        def decode(request):
            calls.append(request)
            if len(calls) == 2:
                app._dictation_session.cancel(token)
                return {"text": "Recovered words.", "language": "en"}
            return {"text": "", "segments": [], "language": "en"}

        namespace["asr"].transcribe = decode
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        self.assertEqual(len(calls), 2)
        app._insert.assert_not_called()
        app._save_last_dictation.assert_not_called()
        app._report_dictation_issue.assert_not_called()

    def test_failed_warmup_recovers_on_next_dictation_without_waiting(self):
        decode = Mock(return_value={"text": "Recovered speech.", "language": "en"})
        app, namespace = self._processing_app(decode)
        app._dictation_model_loaded.clear()
        app._dictation_warmup_started_at = time.monotonic()
        app._warm_up_model = Mock(return_value=False)
        app._model_warmup_is_current = lambda *args: True
        app._restart_hud_active = False
        app._pending_state = "loading"
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}):
            app_method("_warm_up", {"time": time, "os": os})(app, "turbo", 1, "startup")
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "0")
        self.assertFalse(app._dictation_model_loaded.is_set())
        token = app._dictation_session.start_capture()
        with patch.object(app._dictation_model_loaded, "wait", side_effect=AssertionError("warmup gate")):
            app_method("_transcribe", namespace)(app, session_token=token)
        decode.assert_called_once()
        app._insert.assert_called_once_with("Recovered speech.")
        self.assertTrue(app._dictation_model_loaded.is_set())

    def test_transient_asr_failure_does_not_block_next_dictation(self):
        decode = Mock(side_effect=[RuntimeError("temporary ASR failure"),
                                   {"text": "Recovered speech.", "language": "en"}])
        app, namespace = self._processing_app(decode)
        app._dictation_model_loaded.clear()
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        self.assertFalse(app._dictation_model_loaded.is_set())
        app._insert.assert_not_called()
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        app._insert.assert_called_once_with("Recovered speech.")
        self.assertTrue(app._dictation_model_loaded.is_set())

    def test_response_for_previous_model_does_not_mark_new_model_ready(self):
        app, namespace = self._processing_app(None)
        app._dictation_model_loaded.clear()

        def decode(request):
            app._dictation_model_key = "large-v3"
            return {"text": "Previous model speech.", "language": "en"}

        namespace["asr"].transcribe = decode
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        self.assertFalse(app._dictation_model_loaded.is_set())

    def test_failed_paste_retains_text_without_automatic_notification(self):
        notification = Mock()
        app = SimpleNamespace(_log=Mock(), _app_mode=SimpleNamespace(app_name="Dictation"))
        self.assertFalse(app_method("_insert", {"paste_text": Mock(return_value=False),
                               "rumps": SimpleNamespace(notification=notification)})(app, "Saved text."))
        self.assertEqual(app._last_dictation_text, "Saved text.")
        notification.assert_not_called()

    def test_old_done_callback_cannot_change_new_capture(self):
        sessions = DictationSessionController()
        old = sessions.start_capture()
        self.assertTrue(sessions.begin_processing(old))
        sessions.finish_processing(old, done=True, callback=lambda: None)
        new = sessions.start_capture()
        callback = Mock()
        self.assertFalse(sessions.complete_done(old, callback))
        callback.assert_not_called()
        self.assertTrue(sessions.is_current(new))
        self.assertEqual(sessions.state, "recording")

    def test_processing_blocks_a_second_capture_and_finishes_once(self):
        sessions = DictationSessionController()
        token = sessions.start_capture()
        self.assertTrue(sessions.begin_processing(token))
        self.assertIsNone(sessions.start_capture())
        callback = Mock()
        self.assertTrue(sessions.finish_processing(token, done=False, callback=callback))
        self.assertFalse(sessions.finish_processing(token, done=False, callback=callback))
        callback.assert_called_once()

    def test_restart_invalidates_pending_insert_in_actual_app_method(self):
        sessions = DictationSessionController()
        token = sessions.start_capture()
        sessions.begin_processing(token)
        app = SimpleNamespace(_dictation_session=sessions, _insert=Mock(),
                              _dictation_feedback=SimpleNamespace(hide_processing=Mock()))
        sessions.invalidate(state="restarting")
        self.assertFalse(app_method("_insert_then_hide_processing_hud")(app, "late text", session_token=token))
        app._insert.assert_not_called()
        app._dictation_feedback.hide_processing.assert_not_called()

    def test_cancelled_capture_cannot_reset_a_new_session(self):
        sessions = DictationSessionController()
        old = sessions.start_capture()
        sessions.cancel(old)
        new = sessions.start_capture()
        callback = Mock()
        self.assertFalse(sessions.cancel(old, callback))
        callback.assert_not_called()
        self.assertTrue(sessions.is_current(new))

    def test_actual_done_timer_cannot_reset_a_new_session(self):
        sessions = DictationSessionController()
        old = sessions.start_capture()
        sessions.begin_processing(old)
        sessions.finish_processing(old, done=True, callback=lambda: None)
        sessions.start_capture()
        app = SimpleNamespace(_dictation_session=sessions, _pending_state="recording")
        app_method("_finish_dictation_done")(app, old)
        self.assertEqual(app._pending_state, "recording")

    def test_actual_transcribe_ignores_response_after_restart(self):
        entered, release = threading.Event(), threading.Event()

        def decode(request):
            entered.set()
            release.wait(2)
            return {"text": "Actual spoken text.", "language": "en",
                    "segments": [{"start": 0.0, "end": 3.0, "text": "Actual spoken text.", "no_speech_prob": 0.01}]}

        app, namespace = self._processing_app(decode)
        token = app._dictation_session.start_capture()
        errors = []

        def run():
            try:
                app_method("_transcribe", namespace)(app, session_token=token)
            except Exception as exc:
                errors.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        try:
            self.assertTrue(entered.wait(1))
            app._dictation_session.invalidate(state="restarting")
            app._pending_state = "restarting"
        finally:
            release.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        app._insert.assert_not_called()
        self.assertEqual(app._pending_state, "restarting")
        self.assertEqual(app._dictation_session.state, "restarting")
        app._save_last_dictation.assert_not_called()

    def test_actual_transcribe_keeps_normal_success_path(self):
        app, namespace = self._processing_app(lambda request: {
            "text": "Actual spoken text.", "language": "en",
            "segments": [{"start": 0.0, "end": 3.0, "text": "Actual spoken text.", "no_speech_prob": 0.01}],
        })
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        app._insert.assert_called_once_with("Actual spoken text.")
        self.assertFalse(app._processing)
        self.assertEqual(app._pending_state, "done")
        self.assertEqual(app._dictation_session.state, "done")
        self.assertEqual(
            app._update_processing_estimate_scale.call_args.kwargs["rewarm_reason"],
            "warm",
        )

    def test_cold_runs_do_not_train_warm_processing_scale(self):
        update_stats = Mock(return_value={"turbo:english": {"estimate_scale": 1.2, "sample_count": 1}})
        app = SimpleNamespace(
            _dictation_processing_stats={}, _hud_processing_estimate_scale=1.0,
            _current_processing_estimate_scale=Mock(return_value=1.2),
            _save_settings=Mock(), _log=Mock(),
        )
        update = app_method("_update_processing_estimate_scale", {
            "update_dictation_model_estimate_scale": update_stats,
        })
        options = dict(
            model_key="turbo", language_mode=dictation_language.DICTATION_LANGUAGE_ENGLISH,
            transcription_profile=dictation_quality.DICTATION_TRANSCRIBE_PROFILE_QUALITY,
            audio_duration_seconds=10.0, base_processing_seconds=2.0,
            actual_processing_seconds=6.0, fallback_ran=False, error=None,
        )
        update(app, rewarm_reason="idle_rewarm", **options)
        update(app, rewarm_reason="warmup_pending", **options)
        update_stats.assert_not_called()
        update(app, rewarm_reason="warm", **options)
        update_stats.assert_called_once()
        self.assertEqual(update_stats.call_args.kwargs["elapsed_seconds"], 6.0)

    def test_quality_estimate_trains_on_server_processing_time_by_language_mode(self):
        app, namespace = self.long_app(lambda request: {
            "text": "Ready now.", "language": "ru",
            "_server_timing": {
                "queue_wait_seconds": 8.0,
                "processing_seconds": 1.25,
            },
        })
        namespace["asr"].last_transcribe_route = lambda: "server"
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(
            app, session_token=token,
            language_mode=dictation_language.DICTATION_LANGUAGE_ENGLISH_RUSSIAN,
        )
        kwargs = app._update_processing_estimate_scale.call_args.kwargs
        self.assertEqual(kwargs["language_mode"], "english_russian")
        self.assertEqual(kwargs["actual_processing_seconds"], 1.25)
        app._insert.assert_called_once_with("Ready now.")

    def test_idle_heuristic_does_not_train_cold_start_extra(self):
        update_extra = Mock(return_value=9.0)
        app = SimpleNamespace(_hud_rewarm_extra_seconds=18.0, _log=Mock())
        update = app_method("_update_rewarm_extra_estimate", {
            "updated_dictation_rewarm_extra_seconds": update_extra,
        })
        options = dict(
            expected_without_rewarm_seconds=2.0,
            actual_processing_seconds=4.0,
            fallback_ran=False,
        )
        update(app, rewarm_reason="idle_rewarm", **options)
        update_extra.assert_not_called()
        update(app, rewarm_reason="warmup_pending", **options)
        update_extra.assert_called_once()
        self.assertEqual(app._hud_rewarm_extra_seconds, 9.0)

    def test_actual_transcribe_skips_silence_and_releases_session(self):
        decode = Mock()
        app, namespace = self._processing_app(decode)
        app._frames = [np.zeros((16000, 1), dtype=np.float32)]
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        decode.assert_not_called()
        app._insert.assert_not_called()
        self.assertFalse(app._processing)
        self.assertEqual(app._dictation_session.state, "idle")
        self.assertEqual(app._processed_requests_total, 0)
        app._dictation_feedback.show_no_speech.assert_called_once()
        app._report_dictation_issue.assert_not_called()

    def _processing_app(self, decode):
        t = np.arange(16000 * 3, dtype=np.float32) / 16000.0
        frames = [np.sin(2.0 * np.pi * 440.0 * t).reshape(-1, 1) * 0.04]
        model_loaded = threading.Event()
        model_loaded.set()
        feedback = SimpleNamespace(
            hide_processing=Mock(), show_processing=Mock(),
            show_queuing=Mock(),
            show_no_speech=Mock(), show_unrecognized=Mock(),
        )
        app = SimpleNamespace(
            _dictation_session=DictationSessionController(), _frames=frames,
            _dictation_feedback=feedback, _log=Mock(), _dictation_model_key="turbo",
            _hud_processing_estimate_scale=1.0, _dictation_model_loaded=model_loaded,
            _current_processing_estimate_scale=lambda **kwargs: 1.0,
            _current_rewarm_estimate=lambda: SimpleNamespace(extra_seconds=0.0, reason="warm"),
            _current_initial_prompt=lambda **kwargs: None, _mark_asr_activity_completed=Mock(),
            _clean_transcribed_text=lambda text, **kwargs: (text, (), {}), _insert=Mock(),
            _remember_dictation=Mock(),
            _save_last_dictation=Mock(), _save_recent_dictation=Mock(),
            _processed_requests_total=0, _save_settings=Mock(),
            _update_processing_estimate_scale=Mock(),
            _update_rewarm_extra_estimate=Mock(),
            _report_dictation_issue=Mock(),
        )
        app._insert_then_hide_processing_hud = MethodType(app_method("_insert_then_hide_processing_hud"), app)
        app._finish_dictation_done = MethodType(app_method("_finish_dictation_done"), app)
        namespace = {
            "np": np, "os": os, "time": time, "SAMPLE_RATE": 16000,
            "MODELS": {"turbo": "test-model"}, "threading": SimpleNamespace(Timer=Mock()),
            "asr": SimpleNamespace(transcribe=decode, last_transcribe_route=lambda: "in_process"),
            "start_request_queue_monitor": lambda request_id, **callbacks: (
                callbacks["on_running"]() or threading.Event()
            ),
            "whisper_backend": SimpleNamespace(beam_search_available=lambda: True),
            "downmix_to_mono": lambda audio: audio.reshape(-1),
            "dictation_audio_quality_metrics": dictation_audio_quality_metrics,
            "asr_audio_trim_metadata": asr_audio_trim_metadata,
            "estimated_dictation_processing_seconds": lambda **kwargs: 1.0,
            "hud_estimated_processing_seconds": lambda duration: 1.0,
            "hud_clamped_processing_seconds": lambda seconds: seconds,
        }
        return app, namespace
