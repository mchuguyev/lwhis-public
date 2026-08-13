import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class DictationRestartWiringTests(unittest.TestCase):
    def test_menu_exposes_restart_action_before_quit(self):
        source = (ROOT / "dictation_app.py").read_text()

        restart_index = source.index('rumps.MenuItem("🔄 Restart LWhis", callback=self._on_restart)')
        quit_index = source.index('rumps.MenuItem("⏻ Quit", callback=lambda _: rumps.quit_application())')
        self.assertLess(restart_index, quit_index)

    def test_menu_exposes_model_picker_and_shortcuts_help(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn("self._make_model_submenu(", source)
        self.assertIn("DICTATION_MODEL_CHOICES", source)
        self.assertIn("_on_dictation_model_select", source)
        self.assertIn('rumps.MenuItem("⌨️ Shortcuts", callback=self._on_shortcuts_help)', source)
        self.assertIn("show_dictation_shortcuts_help(fallback_alert=rumps.alert)", source)

    def test_menu_restart_callback_requests_menu_restart(self):
        source = (ROOT / "dictation_app.py").read_text()
        tree = ast.parse(source)
        callback = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_on_restart"
        )
        calls = [
            node for node in ast.walk(callback)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_restart_application"
        ]

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].args[0].value, "menu")

    def test_hotkey_routes_option_right_command_to_restart(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn("restart_modifier_hotkey_pressed(", source)
        self.assertIn('self._restart_application("right-command-option")', source)

    def test_restart_uses_delayed_relaunch_before_quitting(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn("relaunch_command_for_process(", source)
        self.assertIn("delayed_relaunch_helper_command(", source)
        self.assertIn("dictation_restart_helper_executable()", source)
        self.assertIn("log_path=LOG_FILE", source)
        self.assertIn("subprocess.Popen(", source)
        self.assertIn("rumps.quit_application", source)

    def test_restart_suppresses_transcription_after_capture_unwinds(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn("transcribe skipped: restarting", source)

    def test_restart_keeps_first_message_readable_before_quit(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn("RESTART_QUIT_DELAY_SECONDS = 1.0", source)

    def test_restart_hud_window_is_carried_across_relaunch(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn("RESTART_MARKER_FILE", source)
        self.assertIn("write_restart_marker(", source)
        self.assertIn("restart_marker_remaining_seconds(", source)
        self.assertIn("_show_pending_restart_hud(", source)

    def test_startup_shows_loading_hud_until_warmup_finishes(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn("self._startup_loading = True", source)
        self.assertIn("self._restart_hud_active = False", source)
        self.assertIn("_show_startup_loading_hud(", source)
        self.assertIn("self._dictation_feedback.show_loading()", source)
        self.assertIn("self._startup_loading = False", source)

    def test_warmup_cleanup_only_hides_startup_loading_state(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn('self._pending_state == "loading"', source)

    def test_model_switch_uses_generation_tracked_warmup(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn("self._dictation_warmup_generation += 1", source)
        self.assertIn("_model_warmup_is_current(", source)
        self.assertIn('self._log(f"[warmup] starting model={model_key} reason={reason}")', source)
        self.assertIn('"[dictation] model selected "', source)

    def test_transcribe_uses_selected_model_key(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn("model_key = self._dictation_model_key", source)
        self.assertIn("model_repo=MODELS[model_key]", source)
        self.assertIn("estimated_dictation_processing_seconds(", source)

    def test_restart_hud_hands_off_to_loading_when_warmup_is_still_running(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn("_finish_restart_hud", source)
        self.assertIn("if self._startup_loading:", source)
        self.assertIn("self._show_startup_loading_hud()", source)

    def test_top_level_menu_can_copy_last_dictation(self):
        source = (ROOT / "dictation_app.py").read_text()

        copy_item = 'rumps.MenuItem("📋 Copy Last Dictation", callback=self._on_copy_last_dictation)'
        self.assertEqual(source.count(copy_item), 1)
        dictation_menu_index = source.index("self._make_dictation_menu(input_devices)")
        copy_index = source.index(copy_item)
        accessibility_index = source.index(
            'rumps.MenuItem("🔐 Accessibility Permission", callback=self._on_paste_permission)'
        )
        self.assertLess(dictation_menu_index, copy_index)
        self.assertLess(copy_index, accessibility_index)
        self.assertIn("self._last_dictation_text = text", source)
        self.assertIn("copy_text_to_clipboard(", source)
        self.assertIn("copied_dictation_notification_message(", source)

    def test_transcribe_hides_processing_hud_before_pasting_text(self):
        source = (ROOT / "dictation_app.py").read_text()
        tree = ast.parse(source)
        transcribe = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_transcribe"
        )
        direct_insert_calls = [
            node for node in ast.walk(transcribe)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_insert"
        ]
        hide_after_insert_calls = [
            node for node in ast.walk(transcribe)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_insert_then_hide_processing_hud"
        ]

        self.assertEqual(direct_insert_calls, [])
        self.assertEqual(len(hide_after_insert_calls), 2)
        self.assertNotIn("hide_processing(wait=True)", source)
        self.assertIn("wait_for_clipboard_restore=False", source)
        self.assertNotIn("DICTATION_HUD_HIDE_TO_PASTE_SETTLE_SECONDS", source)

    def test_insert_plays_text_pasted_cue_after_successful_paste(self):
        source = (ROOT / "dictation_app.py").read_text()
        tree = ast.parse(source)
        insert = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_insert"
        )
        insert_source = ast.get_source_segment(source, insert)

        self.assertIn("ok = paste_text(", insert_source)
        self.assertIn("if ok:", insert_source)
        self.assertIn("play_audio_cue_async(AUDIO_CUE_TEXT_PASTED", insert_source)
        self.assertLess(
            insert_source.index("ok = paste_text("),
            insert_source.index("play_audio_cue_async(AUDIO_CUE_TEXT_PASTED"),
        )

    def test_restart_releases_lock_before_quitting(self):
        source = (ROOT / "dictation_app.py").read_text()

        self.assertIn("_quit_after_restart", source)
        self.assertIn("_release_app_locks()", source)
        self.assertIn("delayed_relaunch_helper_command(", source)
        self.assertIn("fallback_relaunch_command_for_process(", source)
        self.assertIn("fallback_command=fallback_command", source)
        self.assertIn("wait_pid=os.getpid()", source)
        self.assertIn("confirm_lock_path=self._app_mode.lock_files[0]", source)


if __name__ == "__main__":
    unittest.main()
