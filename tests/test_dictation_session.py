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
import dictation_quality
import dictation_issues
import dictation_input
from asr_audio_filter import asr_audio_trim_metadata
from dictation_debug import dictation_audio_quality_metrics
from dictation_session import DictationSessionController


def app_method(name, namespace=None):
    tree = ast.parse((Path(__file__).resolve().parents[1] / "dictation_app.py").read_text())
    method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)
    scope = dict(vars(dictation_quality))
    scope.update({"uuid": uuid, "replace": replace})
    scope.update(vars(dictation_language))
    scope.update(vars(dictation_issues))
    scope.update(vars(dictation_input))
    scope.update(namespace or {})
    exec(compile(ast.Module(body=[method], type_ignores=[]), "dictation_app.py", "exec"), scope)
    return scope[name]


class DictationSessionTests(unittest.TestCase):
    def short_app(self, decode):
        app, namespace = self._processing_app(decode)
        app._frames = [app._frames[0][:12000]]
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
                app._dictation_feedback.show_processing.assert_called_once()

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
        self.assertEqual(events[:4], ["show", "asr", "paste", "hide"])
        app._insert.assert_called_once_with("All right.")
        app._dictation_feedback.show_processing.assert_called_once_with(
            expected_seconds=1.0, animated=False, auto_hide_seconds=0.5,
        )
        namespace["threading"].Timer.assert_not_called()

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

    def test_subsecond_silence_is_not_retried(self):
        decode = Mock()
        app, namespace = self.short_app(decode)
        app._frames = [np.zeros((12000, 1), dtype=np.float32)]
        token = app._dictation_session.start_capture()
        app_method("_transcribe", namespace)(app, session_token=token)
        decode.assert_not_called()
        app._dictation_feedback.show_no_speech.assert_called_once()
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
        app._dictation_feedback.show_no_speech.assert_called_once()
        app._report_dictation_issue.assert_not_called()

    def _processing_app(self, decode):
        t = np.arange(16000 * 3, dtype=np.float32) / 16000.0
        frames = [np.sin(2.0 * np.pi * 440.0 * t).reshape(-1, 1) * 0.04]
        model_loaded = threading.Event()
        model_loaded.set()
        feedback = SimpleNamespace(
            hide_processing=Mock(), show_processing=Mock(),
            show_no_speech=Mock(), show_unrecognized=Mock(),
        )
        app = SimpleNamespace(
            _dictation_session=DictationSessionController(), _frames=frames,
            _dictation_feedback=feedback, _log=Mock(), _dictation_model_key="turbo",
            _hud_processing_estimate_scale=1.0, _dictation_model_loaded=model_loaded,
            _current_rewarm_estimate=lambda: SimpleNamespace(extra_seconds=0.0, reason="warm"),
            _current_initial_prompt=lambda **kwargs: None, _mark_asr_activity_completed=Mock(),
            _clean_transcribed_text=lambda text, **kwargs: (text, (), {}), _insert=Mock(),
            _save_last_dictation=Mock(), _update_processing_estimate_scale=Mock(),
            _update_rewarm_extra_estimate=Mock(),
            _report_dictation_issue=Mock(),
        )
        app._insert_then_hide_processing_hud = MethodType(app_method("_insert_then_hide_processing_hud"), app)
        app._finish_dictation_done = MethodType(app_method("_finish_dictation_done"), app)
        namespace = {
            "np": np, "time": time, "SAMPLE_RATE": 16000,
            "MODELS": {"turbo": "test-model"}, "threading": SimpleNamespace(Timer=Mock()),
            "asr": SimpleNamespace(transcribe=decode, last_transcribe_route=lambda: "test"),
            "whisper_backend": SimpleNamespace(beam_search_available=lambda: True),
            "downmix_to_mono": lambda audio: audio.reshape(-1),
            "dictation_audio_quality_metrics": dictation_audio_quality_metrics,
            "asr_audio_trim_metadata": asr_audio_trim_metadata,
            "estimated_dictation_processing_seconds": lambda **kwargs: 1.0,
            "hud_estimated_processing_seconds": lambda duration: 1.0,
            "hud_clamped_processing_seconds": lambda seconds: seconds,
        }
        return app, namespace
