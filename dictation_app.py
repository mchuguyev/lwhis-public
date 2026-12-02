#!/usr/bin/env python3
"""LWhis Dictation app shell."""

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import rumps

import asr
import whisper_backend
from app_locks import AppLockError, acquire_lock_files
from app_mode import APP_MODE_DICTATION, app_mode_config, status_title_for_app_mode
from app_paths import dictation_logs_dir, dictation_runtime_dir, dictation_settings_dir
from app_settings import (
    DICTATION_PROCESSED_REQUESTS_SETTINGS_KEY,
    load_app_settings,
    normalized_processed_requests,
    save_app_settings,
)
from appkit_ui import on_main_thread
from asr_audio_filter import asr_audio_trim_metadata, filter_unsupported_transcript_segments
from asr_models import MODELS
from asr_prompt import apply_glossary_corrections, build_initial_prompt, normalize_glossary
from asr_result_filter import (
    ASR_AUDIO_PROFILE_DICTATION,
    repeated_transcript_tail_trim_metadata,
    trailing_transcript_segment_trim_metadata,
    result_after_segment_trim,
    trim_trailing_unsupported_segment,
    trim_repeated_transcript_tail,
)
from audio_capture import downmix_to_mono, is_blackhole_device_name, preferred_input_channels
from audio_duck import (
    AUDIO_MODE_OFF,
    AUDIO_MODE_LABELS,
    AUDIO_MODES,
    DEFAULT_AUDIO_MODE,
    AudioDucker,
)
from audio_feedback import (
    AUDIO_CUE_DICTATION_END,
    AUDIO_CUE_DICTATION_START,
    AUDIO_CUE_TEXT_PASTED,
    preload_audio_cues,
    play_audio_cue_async,
)
from dictation_capture import should_abort_capture_startup
from dictation_session import DictationSessionController
from dictation_input import input_identity, resolve_input_identity
from dictation_capture_process import (
    DictationCaptureWorkerProcess,
    decode_audio_chunk_event,
    dictation_capture_worker_command,
    query_devices_with_worker,
)
from dictation_debug import (
    DICTATION_DEBUG_SETTINGS_KEY,
    DICTATION_DEBUG_USER_SET_SETTINGS_KEY,
    RecentDictationStore,
    dictation_audio_quality_metrics,
    dictation_debug_enabled_from_settings,
    dictation_rejection_reason,
    json_safe,
)
from dictation_clipboard import copied_dictation_notification_message
from last_dictation import LastDictationStore
from dictation_history import DictationHistoryStore, history_item_title
from dictation_feedback import (
    DictationFeedback,
    hud_clamped_processing_seconds,
    hud_estimated_processing_seconds,
)
from dictation_queue_status import (
    FIRST_STATUS_CHECK_SECONDS,
    SECOND_ATTEMPT_FIRST_STATUS_CHECK_SECONDS,
    start_request_queue_monitor,
)
from dictation_help import show_dictation_shortcuts_help
from dictation_paste_hotkey import PasteLastEventTap, PASTE_LAST_EVENT_TAG
from dictation_issues import issue_hud_message, issue_menu_lines, unrecognized_dictation_detail
from dictation_readiness import READINESS_KEYS, collect_readiness, readiness_details
from lwhis_common.runtime_identity import capture_runtime_identity
from lwhis_common.user_notice import visible_notice_log_line
from dictation_processing_estimate import (
    DICTATION_PROCESSING_STATS_SETTINGS_KEY,
    DICTATION_REWARM_EXTRA_DEFAULT_SECONDS,
    dictation_estimate_scale_for_model,
    dictation_processing_stats_key,
    dictation_processing_stats_from_settings,
    dictation_processing_stats_to_settings,
    estimated_dictation_processing_seconds,
    estimated_dictation_rewarm_extra_seconds,
    legacy_dictation_request_lower_bound,
    observed_dictation_processing_seconds,
    update_dictation_model_estimate_scale,
    updated_dictation_rewarm_extra_seconds,
)
from dictation_language import (
    DICTATION_LANGUAGE_ENGLISH,
    DICTATION_LANGUAGE_ENGLISH_RUSSIAN,
    dictation_allowed_result_languages,
    dictation_asr_language,
    dictation_fallback_asr_language,
    dictation_language_mode_for_shift,
)
from dictation_quality import (
    DICTATION_MODEL_KEY,
    DICTATION_MODEL_CHOICES,
    DICTATION_SHORT_FAST_QUALITY_FALLBACK_MIN_AUDIO_SECONDS,
    DICTATION_TRANSCRIBE_PROFILE_QUALITY,
    dictation_empty_quality_recovery_options,
    dictation_repetition_recovery_options,
    dictation_model_label,
    dictation_decode_label,
    dictation_result_keep_decision,
    dictation_transcribe_profile,
    dictation_transcribe_kwargs,
    dictation_transcribe_request,
    normalize_dictation_model_key,
    prepare_dictation_audio_for_asr,
    should_run_empty_quality_recovery,
    should_run_repetition_quality_recovery,
    should_run_short_fast_quality_fallback,
)
from dictation_restart import (
    delayed_relaunch_helper_command,
    dictation_restart_helper_executable,
    fallback_relaunch_command_for_process,
    relaunch_command_for_process,
    restart_marker_remaining_seconds,
    restart_modifier_hotkey_pressed,
    write_restart_marker,
)
from input_devices import (
    default_dictation_input_index,
    input_device_name,
    normalize_input_index,
)
from keyboard_state import (
    COMMAND_KEY_CODES,
    OPTION_KEY_CODES,
    RIGHT_COMMAND_KEY_CODE,
    SHIFT_KEY_CODES,
    any_key_is_pressed,
    should_cancel_before_capture_ready,
    should_continue_dictation_recording,
)
from pasteboard import (
    accessibility_permission_alert,
    copy_text_to_clipboard,
    open_accessibility_settings,
    paste_text,
    post_paste_shortcut,
    request_accessibility_permission,
)


HF_TOKEN = os.environ.get("HF_TOKEN")
if HF_TOKEN:
    import huggingface_hub as _hf
    _hf.login(token=HF_TOKEN, add_to_git_credential=False)

APP_DIR = Path(__file__).parent
APP_SETTINGS_DIR = dictation_settings_dir()
APP_LOG_DIR = dictation_logs_dir()
APP_RUNTIME_DIR = dictation_runtime_dir()
LOG_FILE = APP_LOG_DIR / "lwhis.log"
AUDIO_STATE_FILE = APP_RUNTIME_DIR / "audio_duck_state.json"
RESTART_MARKER_FILE = APP_RUNTIME_DIR / "restart_hud.json"

SAMPLE_RATE = 16000
HOLD_THRESHOLD = 0.12
DICTATION_SHORT_HOLD_CANCEL_SECONDS = 0.22
DICTATION_RECORDING_MAX_SECONDS = 180.0
DICTATION_KEY_STATE_GRACE_SECONDS = 0.75
DICTATION_KEY_RELEASE_CONFIRM_SECONDS = 0.2
DICTATION_CAPTURE_STARTUP_TIMEOUT_SECONDS = 4.0
DICTATION_STREAM_ABORT_TIMEOUT_SECONDS = 0.5
DICTATION_STREAM_CLOSE_TIMEOUT_SECONDS = 1.0
DICTATION_CAPTURE_WORKER_ABORT_TIMEOUT_SECONDS = 0.35
DICTATION_CAPTURE_WORKER_STOP_TIMEOUT_SECONDS = 2.0
DICTATION_CAPTURE_WORKER_TERMINATE_TIMEOUT_SECONDS = 0.5
RESTART_QUIT_DELAY_SECONDS = 1.0
AUDIO_DEVICE_QUERY_TIMEOUT_SECONDS = 2.0
AUDIO_DUCK_RESTORE_RETRY_DELAYS_SECONDS = (0.5, 2.0, 5.0, 15.0)
AUDIO_DUCK_RESTORE_OBSERVATION_OFFSETS_SECONDS = (0.5, 2.0)
DICTATION_ERROR_HUD_SECONDS = 8.0 / 3.0
DICTATION_SHORT_TRANSCRIBING_UNTIL_PASTE = True
DICTATION_SHORT_TRANSCRIBING_AUTO_HIDE_SECONDS = 0.5
# Dictation-only punctuation trial; "terms" restores the comma-list prompt.
DICTATION_MIXED_PROMPT_STYLE = "sentence_terms"


class LWhisDictation(rumps.App):
    def __init__(self, *, mode=APP_MODE_DICTATION):
        self._ensure_app_storage_dirs()
        self._cached_devices = []
        self._log(
            "[dictation] app booting "
            f"pid={os.getpid()} executable={sys.executable}"
        )
        self._app_mode = app_mode_config(mode, app_dir=APP_RUNTIME_DIR)
        self._settings = self._load_settings()
        self._settings_lock = threading.RLock()
        devices = self._query_devices(reason="startup")
        self._dictation_input_device = self._settings.get("dictation_input_device")
        self._dictation_input_index = self._initial_dictation_input_index(devices, self._settings)
        if self._dictation_input_device is None and self._dictation_input_index is not None and devices:
            self._dictation_input_device = input_identity(devices[self._dictation_input_index])
        self._dictation_model_key = self._initial_dictation_model_key(self._settings)
        legacy_stats = self._settings.get(DICTATION_PROCESSING_STATS_SETTINGS_KEY)
        self._dictation_processing_stats = dictation_processing_stats_from_settings(self._settings)
        if DICTATION_PROCESSED_REQUESTS_SETTINGS_KEY in self._settings:
            self._processed_requests_total = normalized_processed_requests(
                self._settings[DICTATION_PROCESSED_REQUESTS_SETTINGS_KEY]
            )
        else:
            self._processed_requests_total = legacy_dictation_request_lower_bound(legacy_stats)
        self._audio_mode = self._initial_audio_mode(self._settings)
        self._dictation_debug_capture = dictation_debug_enabled_from_settings(self._settings)
        self._prompt_glossary_terms = normalize_glossary(
            ",".join(self._settings.get("prompt_glossary_terms", []) or [])
        )

        self._recording = False
        self._dictation_session = DictationSessionController()
        self._dictation_control_lock = threading.RLock()
        self._dictation_thread = None
        self._dictation_recording_started_at = None
        self._dictation_capture_generation = 0
        self._dictation_thread_generation = None
        self._dictation_capture_ready = False
        self._dictation_capture_startup_timer = None
        self._dictation_capture_startup_timer_generation = None
        self._dictation_physical_key_seen_down = False
        self._dictation_physical_key_up_since = None
        self._dictation_capture_worker = None
        self._dictation_capture_worker_lock = threading.Lock()
        self._dictation_language_mode = DICTATION_LANGUAGE_ENGLISH
        self._dictation_shift_fallback = False
        self._processing = False
        self._active_dictation_asr_request = None
        self._frames = []
        self._pending_state = "starting"
        self._current_state = None
        self._dictation_model_loaded = threading.Event()
        self._cmd_down_time = None
        self._hold_timer = None
        self._dictation_hotkey_started_at = None
        self._dictation_capture_startup_started_at = None
        self._dictation_short_hold_cancel = False
        self._restart_requested = False
        self._shutdown_requested = False
        self._shutdown_thread = None
        self._startup_loading = True
        self._restart_hud_active = False
        self._last_dictation_text = ""
        self._paste_last_hotkey = None
        self._paste_last_in_flight = False
        self._last_issue = None
        self._displayed_issue = None
        self._issue_until = None
        self._model_menu_items = []
        self._model_menu_busy = None
        self._readiness_running = False
        self._readiness_items = ()
        self._readiness_context = None
        self._readiness_stamp = None
        try:
            self._runtime_identity = capture_runtime_identity(APP_DIR, product="dictation")
        except Exception as exc:
            self._runtime_identity = None
            self._log(f"[dictation] startup identity unavailable: {exc}")
        self._audio_ducker = AudioDucker(
            state_path=AUDIO_STATE_FILE,
            log=self._log,
            on_restore_verified=self._observe_audio_duck_restore_async,
        )
        self._audio_duck_lock = threading.Lock()
        self._audio_duck_io_lock = threading.Lock()
        self._audio_duck_generation = 0
        self._dictation_feedback = DictationFeedback(log=self._log)
        self._last_dictation_store = LastDictationStore(
            log=self._log,
            on_error=lambda detail: self._report_dictation_issue(
                "Last Dictation not saved", detail, show_hud=False,
            ),
        )
        self._recent_dictation_store = RecentDictationStore(log=self._log)
        self._last_dictation_text = self._last_dictation_store.load_text()
        self._dictation_history = DictationHistoryStore(
            log=self._log,
            on_error=lambda detail: self._report_dictation_issue(
                "Dictation history not saved", detail, show_hud=False,
            ),
        )
        self._dictation_history.seed_existing(self._last_dictation_text)
        self._hud_processing_estimate_scale = self._current_processing_estimate_scale()
        self._hud_rewarm_extra_seconds = DICTATION_REWARM_EXTRA_DEFAULT_SECONDS
        self._dictation_warmup_started_at = None
        self._dictation_warmup_generation = 0
        self._last_asr_completed_wall_time = None

        super().__init__(
            self._app_mode.app_name,
            title="◌",
            icon=None,
            menu=self._make_menu_items(devices),
            quit_button=None,
        )

        self._acquire_lock()
        self._log(
            "[dictation] app started "
            f"pid={os.getpid()} executable={sys.executable}"
        )
        if preload_audio_cues():
            self._log("[audio] cue preload completed")
        else:
            self._log("[audio] cue preload skipped")
        self._save_settings()
        self._restore_pending_audio_duck()
        self._setup_state_timer()
        self._show_startup_loading_hud()
        self._show_pending_restart_hud()
        self._setup_key_monitor()
        self._setup_paste_permission()
        self._setup_paste_last_hotkey()
        self._start_model_warmup("startup")

    def _ensure_app_storage_dirs(self):
        for folder in (APP_SETTINGS_DIR, APP_LOG_DIR, APP_RUNTIME_DIR):
            folder.mkdir(parents=True, exist_ok=True)

    def _log_startup_event(self, event, *, started_at=None, elapsed_ms=None, **fields):
        parts = [f"[startup] {event}"]
        if elapsed_ms is None and started_at is not None:
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        if elapsed_ms is not None:
            try:
                parts.append(f"elapsed_ms={float(elapsed_ms):.1f}")
            except (TypeError, ValueError):
                parts.append(f"elapsed_ms={elapsed_ms}")
        for key, value in fields.items():
            if isinstance(value, float):
                rendered = f"{value:.3f}"
            else:
                rendered = str(value)
            parts.append(f"{key}={rendered}")
        self._log(" ".join(parts))

    def _dictation_capture_worker_command(self):
        return dictation_capture_worker_command(
            executable=sys.executable,
            script_path=APP_DIR / "dictation_capture_worker.py",
        )

    def _query_devices(self, *, prefer_cache=False, reason="general"):
        if prefer_cache and self._cached_devices:
            self._log_startup_event(
                "device query cache hit",
                reason=reason,
                devices=len(self._cached_devices),
            )
            return list(self._cached_devices)
        started_at = time.perf_counter()
        try:
            devices = query_devices_with_worker(
                command=self._dictation_capture_worker_command(),
                timeout_seconds=AUDIO_DEVICE_QUERY_TIMEOUT_SECONDS,
            )
            ok = True
        except Exception as exc:
            self._log(f"[dictation] audio device worker query failed: {exc}")
            devices = list(self._cached_devices)
            ok = False
        self._log_startup_event(
            "device query completed",
            elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
            reason=reason,
            ok=bool(ok),
            devices=len(devices),
            source="query" if ok else "fallback",
        )
        if ok:
            self._cached_devices = devices
        return devices

    def _initial_dictation_input_index(self, devices, settings):
        identity = settings.get("dictation_input_device")
        if identity is not None:
            return resolve_input_identity(devices, identity)
        if "dictation_input_index" in settings:
            saved_index = settings.get("dictation_input_index")
            normalized = normalize_input_index(devices, saved_index)
            if normalized is not None:
                self._dictation_input_device = input_identity(devices[normalized])
                return normalized
            if not devices and saved_index is not None:
                try:
                    return int(saved_index)
                except (TypeError, ValueError):
                    return None
            return None
        return default_dictation_input_index(devices, settings.get("mic_index"))

    def _initial_audio_mode(self, settings):
        mode = settings.get("audio_mode", DEFAULT_AUDIO_MODE)
        if mode not in AUDIO_MODES:
            return DEFAULT_AUDIO_MODE
        return mode

    def _initial_dictation_model_key(self, settings):
        return normalize_dictation_model_key(settings.get("dictation_model_key", DICTATION_MODEL_KEY))

    def _input_name(self, index, devices=None, *, prefer_cache=False):
        if devices is None:
            devices = self._query_devices(prefer_cache=prefer_cache, reason="input_name")
        return input_device_name(devices, index)

    def _dictation_input_name(self, devices=None, *, prefer_cache=False):
        identity = getattr(self, "_dictation_input_device", None)
        if isinstance(identity, dict):
            return identity.get("name", "Selected input")
        return self._input_name(
            self._dictation_input_index,
            devices=devices,
            prefer_cache=prefer_cache,
        )

    def _dictation_input_is_blackhole(self, devices=None):
        if self._dictation_input_index is None:
            return False
        return is_blackhole_device_name(
            self._dictation_input_name(devices=devices, prefer_cache=True)
        )

    def _restore_pending_audio_duck(self):
        if self._audio_ducker.restore_pending_state():
            self._log("[audio] restored pending recording volume")

    def _begin_audio_duck_async(self, *, devices=None, startup_started_at=None):
        if self._audio_mode == AUDIO_MODE_OFF:
            self._log_startup_event(
                "audio duck skipped",
                started_at=startup_started_at,
                reason="off",
            )
            return False
        if self._dictation_input_is_blackhole(devices=devices):
            self._log_startup_event(
                "audio duck skipped",
                started_at=startup_started_at,
                reason="blackhole",
            )
            return False
        with self._audio_duck_lock:
            self._audio_duck_generation += 1
            generation = self._audio_duck_generation
        mode = self._audio_mode
        self._log_startup_event(
            "audio duck scheduled",
            started_at=startup_started_at,
            mode=mode,
        )

        def run_audio_duck():
            duck_started_at = time.perf_counter()
            ok = False
            stale = False
            with self._audio_duck_io_lock:
                with self._audio_duck_lock:
                    stale = generation != self._audio_duck_generation or not self._recording
                if not stale:
                    ok = bool(self._audio_ducker.begin(mode))
                    with self._audio_duck_lock:
                        stale = generation != self._audio_duck_generation or not self._recording
                    if stale:
                        self._audio_ducker.restore()
            self._log_startup_event(
                "audio duck completed",
                started_at=startup_started_at,
                duck_elapsed_ms=(time.perf_counter() - duck_started_at) * 1000.0,
                ok=ok,
                stale=stale,
                mode=mode,
            )

        threading.Thread(
            target=run_audio_duck,
            name="lwhis-audio-duck",
            daemon=True,
        ).start()
        return True

    def _restore_audio_duck(self):
        started_at = time.perf_counter()
        with self._audio_duck_lock:
            self._audio_duck_generation += 1
        with self._audio_duck_io_lock:
            restored = self._audio_ducker.restore()
        self._log_startup_event(
            "audio duck restore completed",
            elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
            restored=bool(restored),
        )
        return restored

    def _restore_audio_duck_async(self, *, startup_started_at=None, on_restored=None):
        with self._audio_duck_lock:
            self._audio_duck_generation += 1
            generation = self._audio_duck_generation

        def run_restore():
            restore_started_at = time.perf_counter()
            with self._audio_duck_io_lock:
                with self._audio_duck_lock:
                    stale = generation != self._audio_duck_generation
                restored = False if stale else bool(self._audio_ducker.restore())
            self._log_startup_event(
                "audio duck async restore completed",
                started_at=startup_started_at,
                restore_elapsed_ms=(time.perf_counter() - restore_started_at) * 1000.0,
                restored=restored,
                stale=stale,
            )
            try:
                if on_restored is not None:
                    on_restored(restored)
            finally:
                if not stale and not restored and self._audio_ducker.has_pending_restore:
                    self._retry_audio_duck_restore_async(generation)

        thread = threading.Thread(
            target=run_restore,
            name="lwhis-audio-duck-restore",
            daemon=True,
        )
        thread.start()
        return thread

    def _retry_audio_duck_restore_async(self, generation):
        def run_retry():
            for attempt, delay in enumerate(AUDIO_DUCK_RESTORE_RETRY_DELAYS_SECONDS, start=1):
                time.sleep(delay)
                with self._audio_duck_io_lock:
                    with self._audio_duck_lock:
                        if generation != self._audio_duck_generation or self._recording:
                            return
                    if not self._audio_ducker.has_pending_restore:
                        return
                    restored = bool(self._audio_ducker.restore())
                self._log_startup_event(
                    "audio duck restore retry completed",
                    attempt=attempt,
                    restored=restored,
                )
                if restored:
                    return
            self._log("[audio] volume restore still pending after background retries")

        thread = threading.Thread(
            target=run_retry,
            name="lwhis-audio-duck-restore-retry",
            daemon=True,
        )
        thread.start()
        return thread

    def _observe_audio_duck_restore_async(self, observation):
        with self._audio_duck_lock:
            generation = self._audio_duck_generation

        def is_current():
            with self._audio_duck_lock:
                return (
                    generation == self._audio_duck_generation
                    and not self._recording
                    and not self._shutdown_requested
                )

        if not is_current():
            return None

        def observe():
            for offset in AUDIO_DUCK_RESTORE_OBSERVATION_OFFSETS_SECONDS:
                if not is_current():
                    return
                time.sleep(max(0.0, observation.verified_at + offset - time.monotonic()))
                if not is_current():
                    return
                actual = None
                error = None
                # The reader is pinned to the restored target. Never hold the
                # volume I/O lock: diagnostics must not delay a new duck/restore.
                try:
                    actual = observation.read_volume()
                except Exception as exc:
                    error = str(exc)
                if not is_current():
                    return
                self._log_startup_event(
                    "audio duck restore observed",
                    elapsed_ms=(time.monotonic() - observation.verified_at) * 1000.0,
                    checkpoint_seconds=offset,
                    controller=observation.controller,
                    original_volume=observation.original_volume,
                    target_volume=observation.target_volume,
                    observed_volume=actual,
                    matches_original=None if error is not None else actual == observation.original_volume,
                    error=error,
                )

        thread = threading.Thread(
            target=observe,
            name="lwhis-audio-restore-observer",
            daemon=True,
        )
        thread.start()
        return thread

    def _finish_capture_audio_feedback_async(self, *, play_end_cue, startup_started_at=None):
        def play_end_after_restore(_restored):
            if not play_end_cue or self._shutdown_requested:
                return
            cue_started_at = time.perf_counter()

            def log_played(ok):
                self._log_startup_event(
                    "dictation end cue completed",
                    started_at=startup_started_at,
                    cue_elapsed_ms=(time.perf_counter() - cue_started_at) * 1000.0,
                    ok=bool(ok),
                )

            play_audio_cue_async(AUDIO_CUE_DICTATION_END, on_finished=log_played)

        return self._restore_audio_duck_async(
            startup_started_at=startup_started_at,
            on_restored=play_end_after_restore,
        )

    def _setup_paste_permission(self):
        if request_accessibility_permission(prompt=True):
            return
        self._log("[permissions] accessibility permission is missing")
        self._report_dictation_issue(
            "Paste permission missing",
            "Enable LWhis Dictation in System Settings > Privacy & Security > Accessibility.",
            show_hud=False,
        )

    def _on_paste_permission(self, _):
        trusted = False
        try:
            trusted = request_accessibility_permission(prompt=True, open_settings=False)
        except Exception as exc:
            self._log(f"[permissions] accessibility prompt failed: {exc}")
        opened = False
        try:
            opened = open_accessibility_settings()
        except Exception as exc:
            self._log(f"[permissions] accessibility settings open failed: {exc}")
        self._log(
            "[permissions] accessibility requested "
            f"trusted={bool(trusted)} settings_opened={bool(opened)}"
        )
        alert = accessibility_permission_alert(
            trusted=bool(trusted),
            settings_opened=bool(opened),
        )
        try:
            self._log(visible_notice_log_line("alert", alert["title"], alert["message"]))
            rumps.alert(alert["title"], alert["message"], ok=alert["ok"])
        except Exception:
            pass

    def _acquire_lock(self):
        try:
            self._app_locks = acquire_lock_files(self._app_mode.lock_files)
        except AppLockError as exc:
            self._log(f"[dictation] lock acquire failed: {exc}")
            self._log(visible_notice_log_line("alert", "LWhis is already running."))
            rumps.alert("LWhis is already running.")
            raise SystemExit(1)

    def _load_settings(self):
        return load_app_settings(APP_SETTINGS_DIR, legacy_root=APP_DIR)

    def _save_settings(self):
        try:
            with self._settings_lock:
                payload = dict(self._settings)
                payload["dictation_input_index"] = self._dictation_input_index
                payload["dictation_input_device"] = getattr(self, "_dictation_input_device", None)
                payload["dictation_model_key"] = self._dictation_model_key
                payload["audio_mode"] = self._audio_mode
                payload[DICTATION_DEBUG_SETTINGS_KEY] = self._dictation_debug_capture
                if self._settings.get(DICTATION_DEBUG_USER_SET_SETTINGS_KEY):
                    payload[DICTATION_DEBUG_USER_SET_SETTINGS_KEY] = True
                payload.update(dictation_processing_stats_to_settings(self._dictation_processing_stats))
                payload[DICTATION_PROCESSED_REQUESTS_SETTINGS_KEY] = self._processed_requests_total
                payload["prompt_glossary_terms"] = list(self._prompt_glossary_terms)
                self._settings = payload
                save_app_settings(APP_SETTINGS_DIR, payload)
        except Exception as exc:
            self._log(f"[dictation] settings save failed: {exc}")
            self._report_dictation_issue(
                "Settings not saved",
                f"Current choices work for this session but may be lost after restart. {exc}",
                show_hud=False,
            )

    def _refresh_retry_last_item(self):
        busy = self._recording or self._processing or self._shutdown_requested
        enabled = not busy and self._last_dictation_store.path.is_file()
        if enabled != self._retry_last_enabled:
            self._retry_last_enabled = enabled
            self._retry_last_item.set_callback(self._on_retry_last_dictation if enabled else None)

    def _processed_requests_title(self):
        return f"Dictations pasted: {self._processed_requests_total:,}"

    def _make_menu_items(self, devices=None):
        devices = self._query_devices(reason="menu") if devices is None else devices
        identity = getattr(self, "_dictation_input_device", None)
        if identity is not None:
            self._dictation_input_index = resolve_input_identity(devices, identity)
        input_devices = [(i, dev) for i, dev in enumerate(devices) if dev.get("max_input_channels", 0) > 0]

        self._copy_last_item = rumps.MenuItem("📋 Copy Last Dictation", callback=self._on_copy_last_dictation)
        self._copy_last_enabled = bool(self._last_dictation_text)
        if not self._copy_last_enabled:
            self._copy_last_item.set_callback(None)
        self._processed_requests_item = rumps.MenuItem(self._processed_requests_title())
        self._processed_requests_item._menuitem.setEnabled_(False)
        self._processed_requests_displayed = self._processed_requests_total
        items = [
            self._copy_last_item,
            self._processed_requests_item,
            self._make_history_menu(),
            None,
            self._make_dictation_menu(input_devices, devices),
            rumps.MenuItem("⌨️ Shortcuts", callback=self._on_shortcuts_help),
            None,
            rumps.MenuItem("↻ Restart", callback=self._on_restart),
            rumps.MenuItem("⏻ Quit", callback=self._on_quit),
        ]
        return items

    def _make_submenu(self, title, children):
        menu = rumps.MenuItem(title)
        for child in children:
            if child is None:
                menu.add(rumps.separator)
            else:
                menu.add(child)
        return menu

    def _make_history_menu(self):
        self._history_menu = self._make_submenu("Last Dictations", [rumps.MenuItem("No saved dictations")])
        self._displayed_history = None
        self._refresh_history_menu()
        return self._history_menu

    def _refresh_history_menu(self):
        entries = self._dictation_history.snapshot()
        if entries == self._displayed_history:
            return
        self._history_menu.clear()
        if entries:
            hint = rumps.MenuItem("Click a dictation to copy")
            hint._menuitem.setEnabled_(False)
            self._history_menu.add(hint)
            self._history_menu.add(rumps.separator)
            for position, entry in enumerate(entries, 1):
                item = rumps.MenuItem(
                    history_item_title(entry, position),
                    callback=lambda _, text=entry.text: self._copy_dictation_text(text),
                )
                item._menuitem.setToolTip_(entry.text[:600])
                self._history_menu.add(item)
        self._history_menu._menuitem.setEnabled_(bool(entries))
        self._displayed_history = entries

    def _remember_dictation(self, text):
        try:
            self._dictation_history.append(text)
        except Exception as exc:
            self._report_dictation_issue("Dictation history not saved", str(exc), show_hud=False)

    def _make_input_submenu(self, title, input_devices, selected_index, callback):
        children = []
        default_label = ("✓ " if selected_index is None else "  ") + "Default"
        default_item = rumps.MenuItem(default_label, callback=callback)
        default_item._lw_input_index = None
        default_item._lw_input_identity = None
        children.append(default_item)
        for i, dev in input_devices:
            label = ("✓ " if i == selected_index else "  ") + dev.get("name", f"Input {i}")
            item = rumps.MenuItem(label, callback=callback)
            item._lw_input_index = i
            item._lw_input_identity = input_identity(dev)
            children.append(item)
        return self._make_submenu(title, children)

    def _make_model_submenu(self, title):
        children = []
        self._model_menu_items = children
        self._model_menu_busy = None
        for model_key in DICTATION_MODEL_CHOICES:
            label = ("✓ " if model_key == self._dictation_model_key else "  ")
            label += dictation_model_label(model_key)
            item = rumps.MenuItem(label, callback=self._on_dictation_model_select)
            item._lw_dictation_model_key = model_key
            children.append(item)
        return self._make_submenu(title, children)

    def _make_dictation_menu(self, input_devices, devices):
        audio_items = []
        for mode in AUDIO_MODES:
            label = ("✓ " if mode == self._audio_mode else "  ") + AUDIO_MODE_LABELS[mode]
            item = rumps.MenuItem(label, callback=self._on_audio_mode_select)
            item._lw_audio_mode = mode
            audio_items.append(item)
        debug_label = ("✓ " if self._dictation_debug_capture else "  ") + "Keep 5 Diagnostic Recordings"
        self._retry_last_item = rumps.MenuItem("Retry Last Dictation")
        self._retry_last_enabled = False
        self._refresh_retry_last_item()
        return self._make_submenu("⚙️ Settings", [
            self._make_input_submenu(
                f"Input: {self._dictation_input_name(devices)}",
                input_devices,
                self._dictation_input_index,
                self._on_dictation_input_select,
            ),
            self._make_model_submenu(f"🧠 Model: {dictation_model_label(self._dictation_model_key)}"),
            self._make_submenu("Audio During Dictation", audio_items),
            rumps.MenuItem(debug_label, callback=self._on_dictation_debug_toggle),
            None,
            rumps.MenuItem("Reveal Last Dictation", callback=self._on_dictation_debug_reveal),
            self._retry_last_item,
            None,
            self._make_readiness_menu(),
            self._make_issue_menu(),
            rumps.MenuItem("🔐 Accessibility Permission", callback=self._on_paste_permission),
        ])

    def _make_readiness_menu(self):
        self._readiness_display_key = None
        self._readiness_check_item = rumps.MenuItem("Check Now", callback=self._on_check_readiness)
        self._readiness_rows = [rumps.MenuItem(f"{name}: Not checked") for name in READINESS_KEYS]
        self._readiness_copy_item = rumps.MenuItem("Copy Check Details")
        self._readiness_menu = self._make_submenu("Readiness", [
            self._readiness_check_item, None, *self._readiness_rows, None, self._readiness_copy_item,
        ])
        self._refresh_readiness_menu()
        return self._readiness_menu

    def _current_readiness_context(self):
        return (self._dictation_model_key, self._dictation_input_index)

    def _refresh_readiness_menu(self):
        busy = self._recording or self._processing or self._shutdown_requested
        key = (busy, self._readiness_running, self._current_readiness_context(),
               self._readiness_context, self._readiness_items, self._readiness_stamp)
        if key == self._readiness_display_key:
            return
        self._readiness_display_key = key
        self._readiness_check_item.title = "Checking..." if self._readiness_running else "Check Now"
        self._readiness_check_item.set_callback(None if busy or self._readiness_running else self._on_check_readiness)
        stale = self._readiness_context != self._current_readiness_context()
        items = () if stale else self._readiness_items
        self._readiness_menu.title = (f"Readiness: checked {self._readiness_stamp}"
                                      if items else "Readiness")
        for row, name, result in zip(self._readiness_rows, READINESS_KEYS, items or (None,) * len(READINESS_KEYS)):
            row.title = result.title if result else f"{name}: Not checked"
            row._menuitem.setToolTip_(result.detail if result else None)
        self._readiness_copy_item.set_callback(self._on_copy_readiness if items else None)

    def _on_copy_readiness(self, _):
        if self._readiness_context == self._current_readiness_context() and self._readiness_items:
            copy_text_to_clipboard(readiness_details(self._readiness_items), log=self._log)

    def _on_check_readiness(self, _):
        if self._readiness_running or self._recording or self._processing or self._shutdown_requested:
            return
        context = self._current_readiness_context()
        model_key, input_index = context
        generation = self._dictation_capture_generation
        worker_command = self._dictation_capture_worker_command()
        self._readiness_running = True
        self._refresh_readiness_menu()

        def probe():
            try:
                items = collect_readiness(
                    app_root=APP_DIR, running_identity=self._runtime_identity,
                    model_repo=MODELS[model_key], input_index=input_index, worker_command=worker_command,
                    input_device=getattr(self, "_dictation_input_device", None),
                )
            except Exception as exc:
                self._log(f"[dictation] readiness check failed: {exc}")
                items = ()

            def finish():
                self._readiness_running = False
                if self._shutdown_requested:
                    return
                if (context == self._current_readiness_context()
                        and generation == self._dictation_capture_generation):
                    self._readiness_items = items
                    self._readiness_context = context
                    self._readiness_stamp = time.strftime("%H:%M:%S")
                    self._log("[dictation] readiness check\n" + readiness_details(items))
                self._refresh_readiness_menu()

            on_main_thread(finish)

        threading.Thread(target=probe, name="lwhis-readiness", daemon=True).start()

    def _make_issue_menu(self):
        self._issue_menu = self._make_submenu("Last Issue", [rumps.MenuItem("No issues this session")])
        self._displayed_issue = object()
        self._refresh_issue_menu()
        return self._issue_menu

    def _refresh_issue_menu(self):
        issue = self._last_issue
        if issue is self._displayed_issue:
            return
        self._issue_menu.clear()
        if issue is None:
            self._issue_menu.title = "Last Issue"
        else:
            stamp, summary, detail = issue
            title, _ = issue_hud_message(summary, detail)
            self._issue_menu.title = f"Last Issue: {title}"
            self._issue_menu.add(rumps.MenuItem(f"{stamp}: {summary}"))
            for line in issue_menu_lines(detail):
                self._issue_menu.add(rumps.MenuItem(line))
            self._issue_menu.add(rumps.separator)
            self._issue_menu.add(rumps.MenuItem("Copy Issue Details", callback=self._on_copy_issue_details))
        self._issue_menu._menuitem.setEnabled_(issue is not None)
        self._displayed_issue = issue

    def _report_dictation_issue(self, summary, detail, *, show_hud=True):
        issue = (time.strftime("%H:%M:%S"), summary, str(detail))
        generation = self._dictation_capture_generation
        self._last_issue = issue
        self._log(f"[dictation] {summary}: {detail}")

        def show():
            if self._last_issue is not issue or self._shutdown_requested:
                return
            self._refresh_issue_menu()
            if generation != self._dictation_capture_generation:
                return
            if show_hud and not self._recording and not self._processing:
                self._pending_state = "error"
                self._issue_until = time.monotonic() + DICTATION_ERROR_HUD_SECONDS
                title, message = issue_hud_message(summary, detail)
                self._dictation_feedback.show_error(title, message)

        on_main_thread(show)

    def _on_copy_issue_details(self, _):
        if self._last_issue:
            copy_text_to_clipboard("\n".join(self._last_issue), log=self._log)

    def _poll_feedback_state(self):
        self._refresh_readiness_menu()
        self._refresh_issue_menu()
        self._refresh_history_menu()
        if self._processed_requests_total != self._processed_requests_displayed:
            self._processed_requests_item.title = self._processed_requests_title()
            self._processed_requests_displayed = self._processed_requests_total
        copy_enabled = bool(self._last_dictation_text)
        if copy_enabled != self._copy_last_enabled:
            self._copy_last_item.set_callback(self._on_copy_last_dictation if copy_enabled else None)
            self._copy_last_enabled = copy_enabled
        if self._issue_until is not None and time.monotonic() >= self._issue_until:
            self._issue_until = None
            if self._pending_state == "error" and not self._recording and not self._processing:
                self._pending_state = "idle"
                self._dictation_feedback.hide_processing()
        busy = self._recording or self._processing or self._shutdown_requested
        if busy != self._model_menu_busy:
            for item in self._model_menu_items:
                item.set_callback(None if busy else self._on_dictation_model_select)
            self._model_menu_busy = busy
        if hasattr(self, "_retry_last_item"):
            self._refresh_retry_last_item()

    def _refresh_menu(self):
        self.menu.clear()
        for item in self._make_menu_items():
            if item is None:
                self.menu.add(rumps.separator)
            else:
                self.menu.add(item)

    def _on_dictation_input_select(self, sender):
        if self._recording or self._processing or self._shutdown_requested:
            return
        self._dictation_input_index = sender._lw_input_index
        self._dictation_input_device = getattr(sender, "_lw_input_identity", None)
        self._readiness_context = None
        self._save_settings()
        self._refresh_menu()

    def _on_dictation_debug_toggle(self, _):
        self._dictation_debug_capture = not self._dictation_debug_capture
        self._settings[DICTATION_DEBUG_USER_SET_SETTINGS_KEY] = True
        self._save_settings()
        self._refresh_menu()

    def _on_dictation_debug_reveal(self, _):
        path = self._last_dictation_store.path
        if path.exists():
            subprocess.run(["open", "-R", str(path)], check=False)
        else:
            self._report_dictation_issue("No saved dictation", "Complete a dictation first.")

    def _on_audio_mode_select(self, sender):
        self._audio_mode = sender._lw_audio_mode
        self._save_settings()
        self._refresh_menu()

    def _on_retry_last_dictation(self, _):
        with self._dictation_control_lock:
            if self._recording or self._processing or self._shutdown_requested:
                return
            token = self._dictation_session.start_capture()
            if token is None:
                return
            self._dictation_capture_generation += 1
            self._processing = True
            self._pending_state = "processing"
        threading.Thread(target=self._retry_last_dictation, args=(token,), daemon=True).start()

    def _retry_last_dictation(self, token):
        try:
            if not self._last_dictation_store.flush(timeout_seconds=0):
                raise RuntimeError("Last Dictation is still being saved. Try again in a moment.")
            audio, sample_rate, metadata = self._last_dictation_store.load_audio()
            if sample_rate != SAMPLE_RATE:
                raise ValueError("Saved audio has an unsupported sample rate.")
        except Exception as exc:
            def failed():
                self._processing = False
                self._pending_state = "idle"
                self._dictation_feedback.hide_processing()
                self._report_dictation_issue("Saved audio unavailable", str(exc))
            self._dictation_session.cancel(token, failed)
            return
        if self._dictation_session.is_current(token):
            self._transcribe(session_token=token, frames=[audio],
                             language_mode=metadata.get("language_mode", DICTATION_LANGUAGE_ENGLISH))

    def _on_dictation_model_select(self, sender):
        if self._recording or self._processing or self._shutdown_requested:
            return
        model_key = normalize_dictation_model_key(sender._lw_dictation_model_key)
        if model_key == self._dictation_model_key:
            return
        previous_model_key = self._dictation_model_key
        self._dictation_model_key = model_key
        self._dictation_model_loaded.clear()
        self._last_asr_completed_wall_time = None
        self._hud_processing_estimate_scale = self._current_processing_estimate_scale()
        self._save_settings()
        self._refresh_menu()
        self._startup_loading = True
        self._pending_state = "loading"
        self._dictation_feedback.show_loading()
        self._log(
            "[dictation] model selected "
            f"{previous_model_key}->{model_key}"
        )
        self._start_model_warmup("model_select")

    def _on_shortcuts_help(self, _):
        try:
            show_dictation_shortcuts_help(fallback_alert=rumps.alert)
        except Exception as exc:
            self._log(f"[dictation] shortcuts help unavailable: {exc}")

    def _on_copy_last_dictation(self, _):
        self._copy_dictation_text(self._last_dictation_text)

    def _copy_dictation_text(self, text):
        if not text:
            return
        if copy_text_to_clipboard(text, log=self._log):
            play_audio_cue_async(AUDIO_CUE_TEXT_PASTED)
            try:
                rumps.notification(
                    self._app_mode.app_name,
                    "Dictation copied",
                    copied_dictation_notification_message(text),
                    sound=False,
                )
            except Exception:
                pass

    def _setup_paste_last_hotkey(self):
        try:
            self._paste_last_hotkey = PasteLastEventTap(self._on_paste_last_hotkey, log=self._log)
            if self._paste_last_hotkey.start():
                self._log("[hotkey] Left Command+Shift+V ready")
                return
        except Exception as exc:
            self._log(f"[hotkey] Left Command+Shift+V unavailable: {exc}")
        self._report_dictation_issue(
            "Last Dictation shortcut unavailable",
            "Enable Accessibility for LWhis Dictation, then restart it. Copy Last Dictation remains available in the menu.",
            show_hud=False,
        )

    def _on_paste_last_hotkey(self):
        with self._dictation_control_lock:
            if self._shutdown_requested:
                return
            self._cancel_current_dictation(reason="paste last dictation")
            self._cmd_down_time = None
            if self._paste_last_in_flight:
                return
            text = self._last_dictation_text
            if not text:
                self._report_dictation_issue(
                    "No Last Dictation", "Record a dictation before using Left Command+Shift+V.", show_hud=False,
                )
                return
            self._paste_last_in_flight = True

        def paste_last():
            try:
                ok = paste_text(
                    text, log=self._log, restore_clipboard_after_paste=False,
                    post_paste_shortcut=lambda: post_paste_shortcut(event_tag=PASTE_LAST_EVENT_TAG),
                    can_paste=lambda: not self._shutdown_requested,
                )
                if ok:
                    play_audio_cue_async(AUDIO_CUE_TEXT_PASTED)
                elif not self._shutdown_requested:
                    self._report_dictation_issue(
                        "Last Dictation paste failed",
                        "Use Copy Last Dictation in the menu, then paste manually. Check Accessibility permission.",
                        show_hud=False,
                    )
            finally:
                self._paste_last_in_flight = False

        try:
            threading.Thread(target=paste_last, name="lwhis-paste-last", daemon=True).start()
        except Exception:
            self._paste_last_in_flight = False
            raise

    def _on_restart(self, _):
        self._restart_application("menu")

    def _on_quit(self, _):
        self._shutdown_application("menu", restart=False)

    def _setup_state_timer(self):
        rumps.Timer(self._poll_state, 0.1).start()

    def _show_startup_loading_hud(self):
        if self._restart_hud_active or self._recording or self._processing:
            return False
        self._pending_state = "loading"
        self._dictation_feedback.show_loading()
        return True

    def _finish_restart_hud(self):
        self._restart_hud_active = False
        if self._recording or self._processing or self._shutdown_requested:
            return
        if self._startup_loading:
            self._show_startup_loading_hud()
            return
        self._dictation_feedback.hide_processing()
        if self._pending_state == "restarting":
            self._pending_state = "idle"

    def _show_pending_restart_hud(self):
        remaining_seconds = restart_marker_remaining_seconds(RESTART_MARKER_FILE)
        if remaining_seconds <= 0.0:
            return False
        self._restart_hud_active = True
        self._pending_state = "restarting"
        self._dictation_feedback.show_restarting()
        threading.Timer(remaining_seconds, self._finish_restart_hud).start()
        return True

    def _poll_state(self, _):
        self._poll_feedback_state()
        state = self._pending_state
        if state != self._current_state:
            self._current_state = state
            self.title = status_title_for_app_mode(self._app_mode.mode, state)

    def _setup_key_monitor(self):
        from AppKit import NSEvent
        NSFlagsChangedMask = 1 << 12
        NSKeyDownMask = 1 << 10
        try:
            from AppKit import (
                NSEventModifierFlagCommand,
                NSEventModifierFlagOption,
                NSEventModifierFlagShift,
            )
            command_mask = int(NSEventModifierFlagCommand)
            option_mask = int(NSEventModifierFlagOption)
            shift_mask = int(NSEventModifierFlagShift)
        except Exception:
            command_mask = 1 << 20
            option_mask = 1 << 19
            shift_mask = 1 << 17

        def handler(event):
            if self._shutdown_requested:
                return
            key_code = int(event.keyCode())
            flags = int(event.modifierFlags())
            right_command_down = None
            if key_code in OPTION_KEY_CODES:
                right_command_down = any_key_is_pressed((RIGHT_COMMAND_KEY_CODE,))
            if restart_modifier_hotkey_pressed(
                key_code,
                flags,
                command_mask=command_mask,
                option_mask=option_mask,
                right_command_down=right_command_down,
            ):
                self._restart_application("right-command-option")
                return
            if key_code != RIGHT_COMMAND_KEY_CODE:
                return
            cmd_held = bool(flags & command_mask)
            if cmd_held and self._cmd_down_time is None:
                replacing_processing = False
                if self._processing or self._dictation_session.state == "processing":
                    if not self._cancel_current_dictation(reason="new recording"):
                        return
                    replacing_processing = True
                if not replacing_processing and (
                    self._dictation_capture_thread_active()
                    or self._dictation_capture_worker_active()
                ):
                    self._force_stop_dictation_capture("right-command re-press")
                    return
                if self._dictation_thread and self._dictation_thread.is_alive():
                    self._log("[dictation] stale capture thread still unwinding")
                self._cmd_down_time = time.perf_counter()
                self._dictation_hotkey_started_at = self._cmd_down_time
                self._dictation_capture_startup_started_at = None
                self._dictation_short_hold_cancel = False
                self._dictation_shift_fallback = bool(flags & shift_mask)
                self._log_startup_event(
                    "hotkey down",
                    started_at=self._dictation_hotkey_started_at,
                    hold_threshold_ms=HOLD_THRESHOLD * 1000.0,
                    short_hold_cancel_ms=DICTATION_SHORT_HOLD_CANCEL_SECONDS * 1000.0,
                    shift=bool(self._dictation_shift_fallback),
                )
                self._hold_timer = threading.Timer(HOLD_THRESHOLD, self._maybe_start)
                self._hold_timer.start()
            elif not cmd_held and self._cmd_down_time is not None:
                released_at = time.perf_counter()
                hold_elapsed = released_at - self._cmd_down_time
                short_hold = hold_elapsed < DICTATION_SHORT_HOLD_CANCEL_SECONDS
                self._log_startup_event(
                    "hotkey up",
                    started_at=self._dictation_hotkey_started_at,
                    hold_elapsed_ms=hold_elapsed * 1000.0,
                    short_hold=short_hold,
                )
                self._cmd_down_time = None
                self._dictation_shift_fallback = False
                if self._hold_timer:
                    self._hold_timer.cancel()
                    self._hold_timer = None
                if (
                    self._recording
                    or self._pending_state == "recording"
                    or self._dictation_capture_thread_active()
                    or self._dictation_capture_worker_active()
                ):
                    if short_hold:
                        self._dictation_short_hold_cancel = True
                    self._force_stop_dictation_capture("right-command release")
                else:
                    self._dictation_hotkey_started_at = None

        def observe_escape(event):
            self._on_escape_key(event)

        NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(NSFlagsChangedMask, handler)
        NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(
            NSKeyDownMask, observe_escape,
        )
        NSEvent.addLocalMonitorForEventsMatchingMask_handler_(
            NSKeyDownMask, lambda event: None if self._on_escape_key(event) else event,
        )

    def _on_escape_key(self, event):
        if int(event.keyCode()) != 53:
            return False
        return self._cancel_current_dictation()

    def _cancel_pending_dictation_asr(self):
        active = getattr(self, "_active_dictation_asr_request", None)
        self._active_dictation_asr_request = None
        if active is None:
            return

        def cancel():
            try:
                accepted = asr.cancel_request(active[1])
                self._log(f"[dictation] pending ASR cancellation supported={accepted}")
            except Exception as exc:
                self._log(f"[dictation] pending ASR cancellation unavailable: {exc}")
        threading.Thread(target=cancel, name="lwhis-asr-cancel", daemon=True).start()

    def _cancel_current_dictation(self, reason="Escape"):
        with self._dictation_control_lock:
            if self._shutdown_requested:
                return False
            if not self._hold_timer and self._dictation_session.state not in {"recording", "processing"}:
                return False
            if self._hold_timer:
                self._hold_timer.cancel()
                self._hold_timer = None
            self._dictation_session.invalidate()
            if hasattr(self, "_cancel_pending_dictation_asr"):
                self._cancel_pending_dictation_asr()
            self._dictation_capture_generation += 1
            self._cancel_dictation_capture_startup_watchdog()
            self._recording = False
            self._processing = False
            self._dictation_capture_ready = False
            self._cmd_down_time = None
            self._dictation_hotkey_started_at = None
            self._dictation_capture_startup_started_at = None
            self._dictation_short_hold_cancel = False
            self._dictation_shift_fallback = False
            self._frames = []
            self._pending_state = "idle"
            self._dictation_feedback.hide_processing()
            self._finish_active_dictation_capture_worker_async(
                reason.lower(), graceful_timeout_seconds=DICTATION_CAPTURE_WORKER_ABORT_TIMEOUT_SECONDS,
            )
            self._restore_audio_duck_async()
            self._log(f"[dictation] cancelled with {reason}")
            return True

    def _schedule_relaunch(self):
        command = relaunch_command_for_process()
        fallback_command = fallback_relaunch_command_for_process()
        helper_command = delayed_relaunch_helper_command(
            command,
            fallback_command=fallback_command,
            helper_executable=self._restart_helper_executable(),
            wait_pid=os.getpid(),
            log_path=LOG_FILE,
            confirm_lock_path=self._app_mode.lock_files[0] if self._app_mode.lock_files else None,
        )
        self._log(
            "[dictation] restart helper scheduled "
            f"helper={helper_command[0]} command={command} "
            f"fallback_command={fallback_command} wait_pid={os.getpid()}"
        )
        subprocess.Popen(
            helper_command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            start_new_session=True,
        )

    def _restart_helper_executable(self):
        bundled_helper = dictation_restart_helper_executable()
        if bundled_helper is not None:
            return bundled_helper
        candidate = APP_DIR / "venv" / "bin" / "python"
        if candidate.exists():
            return str(candidate)
        return sys.executable

    def _release_app_locks(self):
        locks = getattr(self, "_app_locks", None)
        if locks is None:
            return
        try:
            locks.release()
        except Exception as exc:
            self._log(f"[dictation] app lock release failed: {exc}")
        else:
            self._log("[dictation] app locks released")
        finally:
            self._app_locks = None

    def _quit_after_restart(self):
        self._release_app_locks()
        rumps.quit_application()

    def _restart_application(self, reason):
        return self._shutdown_application(reason, restart=True)

    def _shutdown_application(self, reason, *, restart):
        if self._shutdown_requested:
            return False
        self._shutdown_requested = True
        self._restart_requested = restart
        state = "restarting" if restart else "stopping"
        self._dictation_session.invalidate(state=state)
        self._processing = False
        self._dictation_warmup_generation += 1
        self._startup_loading = False
        if self._hold_timer:
            self._hold_timer.cancel()
            self._hold_timer = None
        self._cancel_dictation_capture_startup_watchdog()
        self._dictation_capture_generation += 1
        self._dictation_capture_ready = False
        self._cmd_down_time = None
        self._dictation_hotkey_started_at = None
        self._dictation_capture_startup_started_at = None
        self._dictation_short_hold_cancel = False
        self._dictation_shift_fallback = False
        self._recording = False
        self._pending_state = state
        if restart:
            self._dictation_feedback.show_restarting()
        else:
            self._dictation_feedback.hide_processing()
        self._log(f"[dictation] {state} requested: {reason}")
        self._finish_active_dictation_capture_worker_async(state)

        def cleanup():
            error = None
            try:
                capture_thread = self._dictation_thread
                if capture_thread is not None and capture_thread.is_alive():
                    capture_thread.join(timeout=DICTATION_CAPTURE_STARTUP_TIMEOUT_SECONDS)
                    if capture_thread.is_alive():
                        raise RuntimeError("capture thread did not stop; retry shutdown")
                # Re-read after the capture thread exits, including a late worker launch.
                worker = self._active_dictation_capture_worker()
                if worker is not None:
                    self._finish_dictation_capture_worker_async(worker, state)
                    timeout = (
                        DICTATION_CAPTURE_WORKER_STOP_TIMEOUT_SECONDS
                        + 2 * DICTATION_CAPTURE_WORKER_TERMINATE_TIMEOUT_SECONDS
                        + 0.5
                    )
                    if not worker.wait_finished(timeout) or worker.is_alive():
                        raise RuntimeError("capture worker did not stop; retry shutdown")
            except Exception as exc:
                error = str(exc)
            try:
                self._restore_audio_duck()
                if not self._last_dictation_store.flush(timeout_seconds=3.0):
                    raise RuntimeError("Last Dictation is still saving; retry shutdown")
                if not self._dictation_history.flush(timeout_seconds=3.0):
                    raise RuntimeError("Dictation history is still saving; retry shutdown")
                if not self._recent_dictation_store.flush(timeout_seconds=1.0):
                    self._log("[dictation] recent diagnostic save still pending at shutdown")
            except Exception as exc:
                error = error or str(exc)
            on_main_thread(lambda: self._finish_shutdown(restart=restart, error=error))

        self._shutdown_thread = threading.Thread(
            target=cleanup,
            name="lwhis-shutdown",
            daemon=True,
        )
        self._shutdown_thread.start()
        return True

    def _finish_shutdown(self, *, restart, error=None):
        try:
            if error is not None:
                raise RuntimeError(error)
            if restart:
                write_restart_marker(RESTART_MARKER_FILE)
                self._schedule_relaunch()
        except Exception as exc:
            self._shutdown_requested = False
            self._restart_requested = False
            self._dictation_session.invalidate()
            self._pending_state = "idle"
            self._dictation_feedback.hide_processing()
            self._log(f"[dictation] shutdown failed: {exc}")
            self._report_dictation_issue("Could not exit", str(exc))
            return False
        if not restart:
            self._quit_after_restart()
            return True
        threading.Timer(
            RESTART_QUIT_DELAY_SECONDS,
            lambda: on_main_thread(self._quit_after_restart),
        ).start()
        return True

    def _dictation_capture_is_current(self, generation):
        return generation == self._dictation_capture_generation

    def _dictation_capture_thread_active(self):
        thread = self._dictation_thread
        return (
            thread is not None
            and thread.is_alive()
            and self._dictation_thread_generation == self._dictation_capture_generation
        )

    def _set_active_dictation_capture_worker(self, worker):
        with self._dictation_capture_worker_lock:
            self._dictation_capture_worker = worker

    def _clear_active_dictation_capture_worker(self, worker):
        with self._dictation_capture_worker_lock:
            if self._dictation_capture_worker is worker:
                self._dictation_capture_worker = None

    def _active_dictation_capture_worker(self):
        with self._dictation_capture_worker_lock:
            return self._dictation_capture_worker

    def _dictation_capture_worker_active(self):
        worker = self._active_dictation_capture_worker()
        return worker is not None and worker.is_alive()

    def _finish_dictation_capture_worker_async(
        self,
        worker,
        reason,
        *,
        graceful_timeout_seconds=None,
    ):
        if worker is None:
            return False
        timeout = (
            DICTATION_CAPTURE_WORKER_STOP_TIMEOUT_SECONDS
            if graceful_timeout_seconds is None
            else graceful_timeout_seconds
        )
        self._log(
            "[dictation] scheduling capture worker release "
            f"pid={worker.pid} reason={reason}"
        )

        def on_finished(result):
            if not worker.is_alive():
                self._clear_active_dictation_capture_worker(worker)
            self._log(
                "[dictation] capture worker release finished "
                f"ok={bool(result.get('ok'))} "
                f"pid={result.get('pid')} "
                f"exit_code={result.get('exit_code')} "
                f"forced={bool(result.get('forced'))} "
                f"killed={bool(result.get('killed'))} "
                f"stop_requested={bool(result.get('stop_requested'))} "
                f"reason={reason}"
            )

        return worker.finish_async(
            reason=reason,
            graceful_timeout_seconds=timeout,
            terminate_timeout_seconds=DICTATION_CAPTURE_WORKER_TERMINATE_TIMEOUT_SECONDS,
            on_finished=on_finished,
        )

    def _finish_active_dictation_capture_worker_async(
        self,
        reason,
        *,
        graceful_timeout_seconds=None,
    ):
        worker = self._active_dictation_capture_worker()
        return self._finish_dictation_capture_worker_async(
            worker,
            reason,
            graceful_timeout_seconds=graceful_timeout_seconds,
        )

    def _cancel_dictation_capture_startup_watchdog(self, generation=None):
        if (
            generation is not None
            and self._dictation_capture_startup_timer_generation != generation
        ):
            return False
        timer = self._dictation_capture_startup_timer
        if timer is None:
            return False
        timer.cancel()
        self._dictation_capture_startup_timer = None
        self._dictation_capture_startup_timer_generation = None
        return True

    def _start_dictation_capture_startup_watchdog(self, generation, startup_started_at):
        self._cancel_dictation_capture_startup_watchdog()
        timer = threading.Timer(
            DICTATION_CAPTURE_STARTUP_TIMEOUT_SECONDS,
            self._abort_dictation_capture_startup_if_pending,
            args=(generation, startup_started_at),
        )
        timer.daemon = True
        self._dictation_capture_startup_timer = timer
        self._dictation_capture_startup_timer_generation = generation
        timer.start()

    def _abort_dictation_capture_startup_if_pending(self, generation, startup_started_at):
        self._abort_dictation_capture_startup(
            "capture startup timeout",
            generation=generation,
            startup_started_at=startup_started_at,
            timeout=True,
        )

    def _abort_dictation_capture_startup(
        self,
        reason,
        *,
        generation=None,
        startup_started_at=None,
        timeout=False,
    ):
        if generation is None:
            generation = self._dictation_capture_generation
        if not self._dictation_capture_is_current(generation):
            return False
        if not should_abort_capture_startup(
            recording=self._recording,
            capture_ready=self._dictation_capture_ready,
            pending_state=self._pending_state,
            thread_active=(
                self._dictation_capture_thread_active()
                or self._dictation_capture_worker_active()
            ),
        ):
            return False

        self._cancel_dictation_capture_startup_watchdog(generation)
        self._dictation_capture_generation += 1
        self._dictation_session.cancel(self._dictation_session.current)
        self._dictation_capture_ready = False
        self._recording = False
        self._cmd_down_time = None
        self._dictation_capture_startup_started_at = None
        self._dictation_hotkey_started_at = None
        self._dictation_short_hold_cancel = False
        if self._pending_state == "recording":
            self._pending_state = "idle"
            self._dictation_feedback.hide_processing()
        event_name = "capture startup timed out" if timeout else "capture startup aborted"
        fields = {"reason": reason}
        if timeout:
            fields["timeout_ms"] = DICTATION_CAPTURE_STARTUP_TIMEOUT_SECONDS * 1000.0
        self._log_startup_event(
            event_name,
            started_at=startup_started_at or time.perf_counter(),
            **fields,
        )
        self._finish_active_dictation_capture_worker_async(
            reason,
            graceful_timeout_seconds=DICTATION_CAPTURE_WORKER_ABORT_TIMEOUT_SECONDS,
        )
        self._restore_audio_duck_async(startup_started_at=startup_started_at)
        if timeout:
            self._report_dictation_issue(
                "Microphone unavailable", "Capture did not start. Check the input device and Microphone permission.",
            )
        return True

    def _force_stop_dictation_capture(self, reason):
        capture_active = (
            self._dictation_capture_thread_active()
            or self._dictation_capture_worker_active()
        )
        if not (self._recording or self._pending_state == "recording" or capture_active):
            return False
        if self._abort_dictation_capture_startup(
            reason,
            startup_started_at=self._dictation_capture_startup_started_at,
        ):
            return True
        self._recording = False
        self._cancel_dictation_capture_startup_watchdog()
        if self._pending_state == "recording":
            self._pending_state = "idle"
            self._dictation_feedback.hide_processing()
        self._log(f"[dictation] force stop requested: {reason}")
        self._finish_active_dictation_capture_worker_async(reason)
        return True

    def _maybe_start(self):
        with self._dictation_control_lock:
            self._start_dictation_capture_if_ready()

    def _start_dictation_capture_if_ready(self):
        if self._shutdown_requested or self._processing or self._cmd_down_time is None:
            return
        if self._dictation_capture_thread_active():
            return
        if self._dictation_capture_worker_active():
            self._log("[dictation] capture worker still unwinding")
            self._finish_active_dictation_capture_worker_async(
                "right-command re-press",
                graceful_timeout_seconds=DICTATION_CAPTURE_WORKER_ABORT_TIMEOUT_SECONDS,
            )
            self._hold_timer = threading.Timer(0.05, self._maybe_start)
            self._hold_timer.daemon = True
            self._hold_timer.start()
            return
        startup_started_at = self._dictation_hotkey_started_at or time.perf_counter()
        self._log_startup_event("hold timer fired", started_at=startup_started_at)
        shift_pressed = any_key_is_pressed(SHIFT_KEY_CODES)
        if shift_pressed is None:
            shift_pressed = self._dictation_shift_fallback
        self._dictation_language_mode = dictation_language_mode_for_shift(shift_pressed)
        if self._dictation_session.start_capture() is None:
            return
        self._dictation_capture_generation += 1
        generation = self._dictation_capture_generation
        self._recording = True
        self._dictation_capture_ready = False
        self._dictation_capture_startup_started_at = startup_started_at
        self._dictation_recording_started_at = time.monotonic()
        self._dictation_physical_key_seen_down = False
        self._dictation_physical_key_up_since = None
        self._dictation_short_hold_cancel = False
        self._frames = []
        self._start_dictation_capture_startup_watchdog(generation, startup_started_at)
        self._dictation_thread_generation = generation
        self._dictation_thread = threading.Thread(
            target=self._record_thread,
            args=(generation,),
            daemon=True,
        )
        self._dictation_thread.start()

    def _record_thread(self, generation):
        session_token = self._dictation_session.current
        language_mode = self._dictation_language_mode
        startup_started_at = self._dictation_capture_startup_started_at or time.perf_counter()
        if not self._dictation_capture_is_current(generation):
            self._log_startup_event(
                "stale capture ignored before thread start",
                started_at=startup_started_at,
                generation=generation,
            )
            return
        self._pending_state = "recording"
        started = self._dictation_recording_started_at or time.monotonic()
        capture_started = False
        short_hold_cancel = False
        frames = []
        worker = None
        capture_error = None
        self._log_startup_event(
            "capture thread started",
            started_at=startup_started_at,
            language_mode=language_mode,
        )
        try:
            if not self._recording:
                self._log_startup_event(
                    "capture cancelled before stream open",
                    started_at=startup_started_at,
                    reason="recording_cleared",
                )
                return
            startup_pressed = any_key_is_pressed(COMMAND_KEY_CODES)
            if should_cancel_before_capture_ready(
                recording=self._recording,
                key_pressed=startup_pressed,
            ):
                self._recording = False
                self._log("[dictation] capture cancelled before stream open: key released")
                return
            if startup_pressed is True:
                self._dictation_physical_key_seen_down = True

            device_index = None
            channels = 1
            devices = None
            input_is_blackhole = False
            if self._dictation_input_index is not None:
                try:
                    devices = self._query_devices(prefer_cache=True, reason="record_start")
                    input_is_blackhole = self._dictation_input_is_blackhole(devices=devices)
                    device = devices[self._dictation_input_index]
                    channels = preferred_input_channels(device)
                    device_index = self._dictation_input_index
                except Exception as exc:
                    self._log_startup_event(
                        "device settings fallback",
                        started_at=startup_started_at,
                        device_index=self._dictation_input_index,
                        error=str(exc),
                    )
                    device_index = None
                    channels = 1
                    self._report_dictation_issue(
                        "Microphone changed", "Selected input is unavailable; using the system default.",
                        show_hud=False,
                    )
            else:
                self._log_startup_event(
                    "device query skipped",
                    started_at=startup_started_at,
                    reason="default_input",
                )
            if not self._dictation_capture_is_current(generation) or not self._recording:
                self._log_startup_event(
                    "capture cancelled before stream open",
                    started_at=startup_started_at,
                    reason="stale_generation"
                    if not self._dictation_capture_is_current(generation)
                    else "recording_cleared",
                )
                return

            worker = DictationCaptureWorkerProcess(
                command=self._dictation_capture_worker_command(),
                sample_rate=SAMPLE_RATE,
                channels=channels,
                device_index=device_index,
                block_size=512,
                device_identity=getattr(self, "_dictation_input_device", None),
                abort_timeout_seconds=DICTATION_STREAM_ABORT_TIMEOUT_SECONDS,
                close_timeout_seconds=DICTATION_STREAM_CLOSE_TIMEOUT_SECONDS,
                log=self._log,
            ).start()
            self._set_active_dictation_capture_worker(worker)
            self._log_startup_event(
                "capture worker started",
                started_at=startup_started_at,
                pid=worker.pid,
                device_index=device_index if device_index is not None else "default",
                channels=channels,
                input_is_blackhole=input_is_blackhole,
                cached_devices=len(devices or []),
            )

            def announce_capture_ready():
                nonlocal started
                if not self._dictation_capture_is_current(generation) or not self._recording:
                    return
                started = time.monotonic()
                self._dictation_recording_started_at = started
                self._dictation_capture_ready = True
                self._cancel_dictation_capture_startup_watchdog(generation)
                cue_started_at = time.perf_counter()

                def log_start_cue(ok):
                    self._log_startup_event(
                        "dictation start cue completed",
                        started_at=startup_started_at,
                        cue_elapsed_ms=(time.perf_counter() - cue_started_at) * 1000.0,
                        ok=bool(ok),
                    )

                play_audio_cue_async(AUDIO_CUE_DICTATION_START, on_finished=log_start_cue)
                hud_started_at = time.perf_counter()
                self._dictation_feedback.show_listening(language_mode)
                self._log_startup_event(
                    "first audio chunk ready",
                    started_at=startup_started_at,
                    language_mode=language_mode,
                    hud_request_ms=(time.perf_counter() - hud_started_at) * 1000.0,
                )

            def handle_worker_event(event):
                nonlocal capture_started, started
                event_type = event.get("type")
                if event_type == "chunk":
                    if not self._dictation_capture_is_current(generation) or not self._recording:
                        return None
                    chunk = decode_audio_chunk_event(event)
                    if not capture_started:
                        announce_capture_ready()
                        if not self._dictation_capture_ready:
                            return None
                        capture_started = True
                    frames.append(chunk.copy())
                    return None
                if event_type == "device_settings_checked":
                    self._log_startup_event(
                        "device settings checked",
                        started_at=startup_started_at,
                        check_elapsed_ms=float(event.get("check_elapsed_ms") or 0.0),
                        device_index=event.get("device_index"),
                        channels=event.get("channels"),
                    )
                    return None
                if event_type == "device_settings_fallback":
                    self._report_dictation_issue(
                        "Microphone changed",
                        "Selected input is unavailable; using the system default. " + str(event.get("error") or ""),
                        show_hud=False,
                    )
                    self._log_startup_event(
                        "device settings fallback",
                        started_at=startup_started_at,
                        device_index=event.get("device_index"),
                        error=event.get("error"),
                    )
                    return None
                if event_type == "stream_opening":
                    self._log_startup_event(
                        "stream opening",
                        started_at=startup_started_at,
                        device_index=event.get("device_index", "default"),
                        channels=event.get("channels"),
                        input_is_blackhole=input_is_blackhole,
                        cached_devices=len(devices or []),
                    )
                    return None
                if event_type == "stream_opened":
                    self._log_startup_event(
                        "stream opened",
                        started_at=startup_started_at,
                        stream_open_ms=float(event.get("stream_open_ms") or 0.0),
                    )
                    return None
                if event_type == "stream_starting":
                    self._log_startup_event("stream starting", started_at=startup_started_at)
                    return None
                if event_type == "stream_started":
                    self._log_startup_event(
                        "stream started",
                        started_at=startup_started_at,
                        stream_start_ms=float(event.get("stream_start_ms") or 0.0),
                    )
                    self._begin_audio_duck_async(
                        devices=devices,
                        startup_started_at=startup_started_at,
                    )
                    startup_pressed = any_key_is_pressed(COMMAND_KEY_CODES)
                    if should_cancel_before_capture_ready(
                        recording=self._recording,
                        key_pressed=startup_pressed,
                    ):
                        self._recording = False
                        self._log("[dictation] capture cancelled before ready: key released")
                    elif startup_pressed is True:
                        self._dictation_physical_key_seen_down = True
                    return None
                if event_type == "release_log":
                    self._log(f"[dictation] capture worker {event.get('message')}")
                    return None
                if event_type == "release_finished":
                    self._log(
                        "[dictation] capture worker stream release finished "
                        f"ok={bool(event.get('ok'))}"
                    )
                    return None
                if event_type == "worker_output_closed":
                    return "worker_output_closed"
                if event_type == "error":
                    raise RuntimeError(event.get("message") or "capture worker failed")
                self._log(f"[dictation] capture worker event ignored: {event_type}")
                return None

            while True:
                if not self._dictation_capture_is_current(generation):
                    self._log_startup_event(
                        "capture stopped: stale generation",
                        started_at=startup_started_at,
                        generation=generation,
                    )
                    return
                event = worker.next_event(timeout_seconds=0.01)
                if event is not None:
                    worker_result = handle_worker_event(event)
                    if worker_result == "worker_output_closed" and self._recording:
                        raise RuntimeError(
                            f"capture worker exited unexpectedly code={worker.poll()}"
                        )
                now = time.monotonic()
                elapsed = now - started
                pressed = any_key_is_pressed(COMMAND_KEY_CODES)
                if pressed is True:
                    self._dictation_physical_key_seen_down = True
                    self._dictation_physical_key_up_since = None
                elif pressed is False and self._dictation_physical_key_seen_down:
                    if self._dictation_physical_key_up_since is None:
                        self._dictation_physical_key_up_since = now
                else:
                    self._dictation_physical_key_up_since = None
                key_up_elapsed = None
                if self._dictation_physical_key_up_since is not None:
                    key_up_elapsed = now - self._dictation_physical_key_up_since
                if not should_continue_dictation_recording(
                    recording=self._recording,
                    key_pressed=pressed,
                    elapsed_seconds=elapsed,
                    max_seconds=DICTATION_RECORDING_MAX_SECONDS,
                    key_state_grace_seconds=DICTATION_KEY_STATE_GRACE_SECONDS,
                    physical_key_seen_down=self._dictation_physical_key_seen_down,
                    key_up_elapsed_seconds=key_up_elapsed,
                    release_confirm_seconds=DICTATION_KEY_RELEASE_CONFIRM_SECONDS,
                ):
                    if pressed is False:
                        self._log("[dictation] stopped by physical key-state fallback")
                    elif elapsed >= DICTATION_RECORDING_MAX_SECONDS:
                        self._log("[dictation] stopped by max-duration failsafe")
                    self._recording = False
                    break
        except Exception as e:
            print(f"[record] {e}")
            self._log(f"[dictation] capture failed: {e}")
            capture_error = str(e)
            self._recording = False
        finally:
            if self._dictation_capture_is_current(generation):
                self._recording = False
                self._dictation_capture_ready = False
                self._cancel_dictation_capture_startup_watchdog(generation)
                if self._pending_state == "recording":
                    self._pending_state = "idle"
                    self._dictation_feedback.hide_processing()
                self._frames = frames
                self._cmd_down_time = None
                self._dictation_recording_started_at = None
                self._dictation_physical_key_seen_down = False
                self._dictation_physical_key_up_since = None
                self._finish_capture_audio_feedback_async(
                    play_end_cue=capture_started,
                    startup_started_at=startup_started_at,
                )
                self._finish_dictation_capture_worker_async(
                    worker,
                    "capture finished",
                )
                short_hold_cancel = self._dictation_short_hold_cancel
                self._log_startup_event(
                    "capture finished",
                    started_at=startup_started_at,
                    frames=len(frames),
                    short_hold_cancel=short_hold_cancel,
                )
                self._dictation_hotkey_started_at = None
                self._dictation_capture_startup_started_at = None
                self._dictation_thread_generation = None
                self._dictation_short_hold_cancel = False
            else:
                self._finish_dictation_capture_worker_async(
                    worker,
                    "stale capture finished",
                    graceful_timeout_seconds=DICTATION_CAPTURE_WORKER_ABORT_TIMEOUT_SECONDS,
                )
                self._log_startup_event(
                    "stale capture finished",
                    started_at=startup_started_at,
                    frames=len(frames),
                    capture_started=capture_started,
                    generation=generation,
                )
                return
        if capture_error:
            if not frames:
                self._dictation_session.cancel(session_token)
            self._report_dictation_issue("Microphone unavailable", capture_error, show_hud=not frames)
            if not frames:
                return
        if short_hold_cancel:
            def cancel_capture():
                self._frames = []
                self._dictation_feedback.hide_processing()
                self._pending_state = "idle"

            self._dictation_session.cancel(session_token, cancel_capture)
            self._log_startup_event(
                "transcribe skipped short hold",
                started_at=startup_started_at,
                min_hold_ms=DICTATION_SHORT_HOLD_CANCEL_SECONDS * 1000.0,
            )
            return
        if self._restart_requested:
            self._frames = []
            self._log("[dictation] transcribe skipped: restarting")
            return
        self._transcribe(language_mode=language_mode, session_token=session_token, frames=frames)

    def _model_warmup_is_current(self, model_key, generation):
        return (
            generation == self._dictation_warmup_generation
            and model_key == self._dictation_model_key
        )

    def _start_model_warmup(self, reason):
        if self._shutdown_requested:
            return
        self._dictation_warmup_generation += 1
        generation = self._dictation_warmup_generation
        model_key = self._dictation_model_key
        self._dictation_model_loaded.clear()
        self._dictation_warmup_started_at = time.monotonic()
        self._log(f"[warmup] starting model={model_key} reason={reason}")
        threading.Thread(
            target=self._warm_up,
            args=(model_key, generation, reason),
            daemon=True,
        ).start()

    def _warm_up(self, model_key, generation, reason):
        started_at = self._dictation_warmup_started_at or time.monotonic()
        warmed = False
        try:
            warmed = self._warm_up_model(model_key)
            if warmed and self._model_warmup_is_current(
                model_key,
                generation,
            ):
                self._dictation_model_loaded.set()
                warmup_elapsed = time.monotonic() - started_at
                self._last_asr_completed_wall_time = time.time()
                self._log(
                    "[warmup] completed "
                    f"model={model_key} reason={reason} elapsed={warmup_elapsed:.2f}s"
                )
        finally:
            if self._model_warmup_is_current(model_key, generation):
                self._startup_loading = False
                self._dictation_warmup_started_at = None
                if not self._restart_hud_active and self._pending_state == "loading":
                    self._dictation_feedback.hide_processing()
                    self._pending_state = "idle"
                if not warmed:
                    self._report_dictation_issue(
                        "Model not ready", "Warmup failed. The next dictation will retry; check the log if it persists.",
                    )

    def _warm_up_model(self, model_key):
        silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
        try:
            asr.transcribe(
                asr.TranscribeRequest(
                    audio=silence,
                    model_repo=MODELS[model_key],
                    sample_rate=SAMPLE_RATE,
                    language=dictation_asr_language(DICTATION_LANGUAGE_ENGLISH),
                    priority=asr.ASR_PRIORITY_HIGH,
                    options={
                        "temperature": 0.0,
                        "condition_on_previous_text": False,
                    },
                )
            )
            return True
        except Exception as e:
            message = f"[warmup] {model_key}: {e}"
            print(message)
            self._log(message)
            return False

    def _current_processing_estimate_scale(self, *, language_mode=None):
        return dictation_estimate_scale_for_model(
            self._dictation_processing_stats,
            self._dictation_model_key,
            language_mode=language_mode,
        )

    def _current_rewarm_estimate(self):
        return estimated_dictation_rewarm_extra_seconds(
            model_loaded=self._dictation_model_loaded.is_set(),
            server_healthy=None,
            warmup_started_at=self._dictation_warmup_started_at,
            now_monotonic=time.monotonic(),
            last_asr_completed_wall_time=self._last_asr_completed_wall_time,
            now_wall_time=time.time(),
            rewarm_extra_seconds=self._hud_rewarm_extra_seconds,
        )

    def _mark_asr_activity_completed(self):
        self._last_asr_completed_wall_time = time.time()

    def _update_processing_estimate_scale(
        self,
        *,
        model_key,
        language_mode,
        transcription_profile,
        audio_duration_seconds,
        base_processing_seconds,
        actual_processing_seconds,
        rewarm_reason,
        fallback_ran,
        error,
    ):
        if transcription_profile != DICTATION_TRANSCRIBE_PROFILE_QUALITY:
            return
        if rewarm_reason != "warm" or fallback_ran or error or actual_processing_seconds is None:
            return
        previous_stats = self._dictation_processing_stats
        previous_scale = self._hud_processing_estimate_scale
        self._dictation_processing_stats = update_dictation_model_estimate_scale(
            self._dictation_processing_stats,
            model_key,
            audio_duration_seconds=audio_duration_seconds,
            expected_seconds=base_processing_seconds,
            elapsed_seconds=actual_processing_seconds,
            language_mode=language_mode,
        )
        self._hud_processing_estimate_scale = self._current_processing_estimate_scale(
            language_mode=language_mode,
        )
        if self._dictation_processing_stats != previous_stats:
            stats_key = dictation_processing_stats_key(model_key, language_mode)
            model_stats = self._dictation_processing_stats.get(stats_key, {})
            self._log(
                "[dictation] processing estimate updated "
                f"model={model_key} language_mode={language_mode} "
                f"scale={previous_scale:.2f}->{self._hud_processing_estimate_scale:.2f} "
                f"samples={int(model_stats.get('sample_count', 0))}"
            )

    def _update_rewarm_extra_estimate(
        self,
        *,
        expected_without_rewarm_seconds,
        actual_processing_seconds,
        rewarm_reason,
        fallback_ran,
    ):
        if rewarm_reason not in {
            "warmup_pending", "server_rewarm", "server_start+warmup_pending",
            "server_start+server_rewarm",
        } or fallback_ran:
            return
        previous_extra = self._hud_rewarm_extra_seconds
        self._hud_rewarm_extra_seconds = updated_dictation_rewarm_extra_seconds(
            previous_extra,
            expected_without_rewarm_seconds,
            actual_processing_seconds,
        )
        if self._hud_rewarm_extra_seconds != previous_extra:
            self._log(
                "[dictation] rewarm estimate updated "
                f"reason={rewarm_reason} "
                f"extra={previous_extra:.2f}->{self._hud_rewarm_extra_seconds:.2f}"
            )

    def _current_initial_prompt(self, *, language_mode=DICTATION_LANGUAGE_ENGLISH):
        prompt_style = (
            DICTATION_MIXED_PROMPT_STYLE
            if language_mode == DICTATION_LANGUAGE_ENGLISH_RUSSIAN
            else None
        )
        return build_initial_prompt(
            self._prompt_glossary_terms,
            prompt_style=prompt_style,
        )

    def _clean_transcribed_text(self, text, *, result=None, audio=None):
        segment_trim = trim_trailing_unsupported_segment(
            result,
            text=text,
            audio=audio,
            sample_rate=SAMPLE_RATE,
            profile=ASR_AUDIO_PROFILE_DICTATION,
        )
        if segment_trim.trimmed:
            self._log(
                "[dictation] trailing unsupported transcript segment trimmed "
                f"reason={segment_trim.reason} start={segment_trim.start}"
            )
        segment_cleanup = trailing_transcript_segment_trim_metadata(segment_trim)
        source_result = result_after_segment_trim(result, segment_cleanup, text=segment_trim.text)
        density_result = filter_unsupported_transcript_segments(
            source_result, audio=audio, sample_rate=SAMPLE_RATE,
            profile=ASR_AUDIO_PROFILE_DICTATION, density_only=True,
        )
        density_cleanup = (
            density_result.get("_segment_cleanup", {}) if density_result is not source_result else {}
        )
        tail_trim = trim_repeated_transcript_tail(density_result.get("text", segment_trim.text))
        if tail_trim.trimmed:
            self._log(
                "[dictation] repeated transcript tail trimmed "
                f"repeat_count={tail_trim.repeat_count} start={tail_trim.start}"
            )
        correction = apply_glossary_corrections(
            tail_trim.text,
            self._prompt_glossary_terms,
        )
        if correction.corrections:
            replacements = ",".join(item.replacement for item in correction.corrections)
            self._log(
                "[dictation] glossary corrected "
                f"count={len(correction.corrections)} replacements={replacements}"
            )
        cleanup = repeated_transcript_tail_trim_metadata(tail_trim)
        cleanup["segment_filter"] = density_cleanup
        cleanup["trailing_segment"] = segment_cleanup
        return correction.text.strip(), correction.corrections, cleanup

    def _transcribe(self, *, language_mode=DICTATION_LANGUAGE_ENGLISH, session_token=None, frames=None):
        session_token = session_token or self._dictation_session.current
        frames = self._frames if frames is None else frames
        if not frames:
            def cancel_empty_capture():
                self._dictation_feedback.hide_processing()
                self._pending_state = "idle"

            self._dictation_session.cancel(session_token, cancel_empty_capture)
            self._log("[dictation] transcribe skipped: no frames")
            return
        if not self._dictation_session.begin_processing(session_token):
            return

        def mark_processing():
            self._processing = True
            self._pending_state = "processing"
            self._dictation_feedback.hide_processing()

        if not self._dictation_session.run_if_current(session_token, mark_processing):
            return
        should_show_done = False
        issue = None
        quiet_issue = None
        neutral_outcome = None
        unrecognized_auto_hide_seconds = None
        complete_processing_hud = False
        processing_started_at = None
        base_processing_seconds = None
        expected_without_rewarm_seconds = None
        expected_processing_seconds = None
        rewarm_estimate = None
        rewarm_extra_seconds = 0.0
        primary_asr_elapsed = 0.0
        fallback_asr_elapsed = 0.0
        insert_elapsed = 0.0
        captured_audio = None
        audio_preparation = None
        fallback_metadata = None
        kept = False
        recent = {
            "model_key": self._dictation_model_key,
            "language_mode": language_mode,
            "primary": None,
            "fallback": None,
        }
        try:
            self._log(f"[dictation] transcribe preparing frames={len(frames)}")
            captured_audio = downmix_to_mono(np.concatenate(frames, axis=0))
            captured_audio_metrics = dictation_audio_quality_metrics(
                captured_audio,
                sample_rate=SAMPLE_RATE,
            )
            audio_preparation = prepare_dictation_audio_for_asr(captured_audio, sample_rate=SAMPLE_RATE)
            audio_trim = audio_preparation.trim
            audio_trim_metrics = asr_audio_trim_metadata(audio_trim, sample_rate=SAMPLE_RATE)
            audio = audio_trim.audio
            audio_metrics = {
                "audio_rms": audio_preparation.rms,
                "audio_peak": audio_preparation.peak,
                "speech_activity_seconds": audio_preparation.active_seconds,
                "speech_activity_ratio": audio_preparation.speech_activity_ratio,
                "audio_duration_seconds": audio_preparation.total_seconds,
            }
            recent["captured_audio_metrics"] = captured_audio_metrics
            recent["asr_audio_metrics"] = audio_metrics
            recent["audio_trim"] = audio_trim_metrics
            recent["audio_preparation_reason"] = audio_preparation.reason
            if not self._dictation_session.is_current(session_token):
                return
            if not audio_preparation.should_transcribe:
                neutral_outcome = "no_speech"
                self._log(
                    "[dictation] transcribe skipped: insufficient speech activity "
                    f"duration={audio_metrics['audio_duration_seconds']:.2f}s "
                    f"captured_duration={captured_audio_metrics['audio_duration_seconds']:.2f}s "
                    f"trimmed={audio_trim_metrics['trimmed']} "
                    f"rms={audio_metrics['audio_rms']:.5f} "
                    f"peak={audio_metrics['audio_peak']:.5f} "
                    f"active={audio_metrics['speech_activity_seconds']:.2f}s "
                    f"ratio={audio_metrics['speech_activity_ratio']:.3f}"
                )
                return
            model_key = self._dictation_model_key
            transcription_profile = dictation_transcribe_profile(
                audio_metrics["audio_duration_seconds"]
            )
            base_processing_seconds = estimated_dictation_processing_seconds(
                model_key=model_key,
                base_seconds=hud_estimated_processing_seconds(
                    audio_metrics["audio_duration_seconds"]
                ),
            )
            self._hud_processing_estimate_scale = self._current_processing_estimate_scale(
                language_mode=language_mode,
            )
            rewarm_estimate = self._current_rewarm_estimate()
            rewarm_extra_seconds = rewarm_estimate.extra_seconds
            expected_without_rewarm_seconds = (
                base_processing_seconds * self._hud_processing_estimate_scale
            )
            expected_processing_seconds = hud_clamped_processing_seconds(
                expected_without_rewarm_seconds + rewarm_extra_seconds
            )
            processing_started_at = time.monotonic()
            complete_processing_hud = (
                transcription_profile == DICTATION_TRANSCRIBE_PROFILE_QUALITY
            )
            beam_available = whisper_backend.beam_search_available()
            decode_label = dictation_decode_label(
                beam_available=beam_available,
                profile=transcription_profile,
            )
            asr_language = dictation_asr_language(language_mode)
            allowed_languages = dictation_allowed_result_languages(language_mode)
            self._log(
                f"[dictation] transcribe starting samples={len(audio)} "
                f"captured_samples={len(captured_audio)} "
                f"trimmed={audio_trim_metrics['trimmed']} "
                f"model={model_key} profile={transcription_profile} decode={decode_label} "
                f"language_mode={language_mode} language={asr_language or 'auto'} "
                f"hud_expected={expected_processing_seconds:.2f}s "
                f"hud_scale={self._hud_processing_estimate_scale:.2f} "
                f"hud_rewarm_extra={rewarm_extra_seconds:.2f}s "
                f"hud_rewarm_reason={rewarm_estimate.reason} "
                f"rms={audio_metrics['audio_rms']:.5f} "
                f"peak={audio_metrics['audio_peak']:.5f} "
                f"active={audio_metrics['speech_activity_seconds']:.2f}s "
                f"ratio={audio_metrics['speech_activity_ratio']:.3f}"
            )
            if not self._dictation_session.is_current(session_token):
                return
            # ASR owns model loading and serialization; a failed warmup is retryable.
            transcribe_kwargs = {}
            result = None
            text = ""
            raw_text = ""
            recognized_text = ""
            glossary_corrections = ()
            transcript_cleanup = {}
            kept = False
            error = None
            fallback_metadata = {
                "first_language": None,
                "fallback_ran": False,
                "fallback_language": None,
                "fallback_result_language": None,
                "final_language": None,
                "primary_profile": transcription_profile,
                "fallback_profile": None,
                "fallback_reason": None,
                "salvage_reason": None,
                "final_profile": transcription_profile,
                "primary_decode_label": decode_label,
                "final_decode_label": decode_label,
            }
            try:
                initial_prompt = self._current_initial_prompt(language_mode=language_mode)

                def run_dictation_asr(*, profile, language_override=None, without_prompt=False,
                                      recover_empty_quality=False, recover_repetition=False,
                                      second_attempt=False):
                    if not self._dictation_session.is_current(session_token):
                        raise RuntimeError("session cancelled")
                    request_prompt = None if without_prompt else initial_prompt
                    request_kwargs = dictation_transcribe_kwargs(
                        beam_available=beam_available,
                        initial_prompt=request_prompt,
                        language_mode=language_mode,
                        language_override=language_override,
                        profile=profile,
                    )
                    started_at = time.monotonic()
                    request = dictation_transcribe_request(
                            audio,
                            model_repo=MODELS[model_key],
                            sample_rate=SAMPLE_RATE,
                            initial_prompt=request_prompt,
                            language_mode=language_mode,
                            language_override=language_override,
                            profile=profile,
                        )
                    if recover_empty_quality:
                        request_kwargs = dictation_empty_quality_recovery_options(request_kwargs)
                        request = replace(
                            request,
                            options=dictation_empty_quality_recovery_options(request.options),
                        )
                    elif recover_repetition:
                        request_kwargs = dictation_repetition_recovery_options(request_kwargs)
                        request = replace(
                            request,
                            options=dictation_repetition_recovery_options(request.options),
                        )
                    request = replace(request, request_id=uuid.uuid4().hex)
                    active = (session_token, request.request_id)
                    def track_request():
                        self._active_dictation_asr_request = active
                    if not self._dictation_session.run_if_current(session_token, track_request):
                        raise RuntimeError("session cancelled")
                    queue_was_shown = False
                    def show_queued():
                        def update():
                            nonlocal queue_was_shown
                            if self._active_dictation_asr_request == active:
                                queue_was_shown = True
                                self._dictation_feedback.show_queuing()
                        self._dictation_session.run_if_current(session_token, update)

                    def show_running():
                        def update():
                            if self._active_dictation_asr_request == active:
                                self._dictation_feedback.show_processing(
                                    expected_seconds=expected_processing_seconds,
                                    animated=complete_processing_hud and not second_attempt,
                                    auto_hide_seconds=(
                                        None if (
                                            DICTATION_SHORT_TRANSCRIBING_UNTIL_PASTE
                                            or complete_processing_hud
                                            or second_attempt
                                            or queue_was_shown
                                        ) else DICTATION_SHORT_TRANSCRIBING_AUTO_HIDE_SECONDS
                                    ),
                                    second_attempt=second_attempt,
                                )
                        self._dictation_session.run_if_current(session_token, update)

                    queue_monitor = None
                    try:
                        queue_monitor = start_request_queue_monitor(
                            request.request_id, on_queued=show_queued, on_running=show_running,
                            first_check_seconds=(
                                SECOND_ATTEMPT_FIRST_STATUS_CHECK_SECONDS
                                if second_attempt else FIRST_STATUS_CHECK_SECONDS
                            ),
                        )
                    except Exception as exc:
                        self._log(f"[dictation] ASR queue status unavailable: {exc}")
                    if queue_monitor is None and os.environ.get(
                        "LWHIS_ASR_DISABLE_SERVER", ""
                    ).strip().lower() in {"1", "true", "yes", "on"}:
                        show_running()
                    try:
                        response = asr.transcribe(request)
                    finally:
                        if queue_monitor is not None:
                            queue_monitor.set()
                        if getattr(self, "_active_dictation_asr_request", None) == active:
                            self._active_dictation_asr_request = None
                    elapsed = time.monotonic() - started_at
                    if self._dictation_session.is_current(session_token):
                        self._mark_asr_activity_completed()
                        if model_key == self._dictation_model_key:
                            self._dictation_model_loaded.set()
                    return response, request_kwargs, elapsed

                result, transcribe_kwargs, primary_asr_elapsed = run_dictation_asr(
                    profile=transcription_profile
                )
                recent["primary"] = {
                    "profile": transcription_profile,
                    "request_kwargs": transcribe_kwargs,
                    "result": result,
                }
                if not self._dictation_session.is_current(session_token):
                    error = "session cancelled"
                    return
                raw_text = result.get("text", "").strip()
                text, glossary_corrections, transcript_cleanup = self._clean_transcribed_text(
                    raw_text,
                    result=result,
                    audio=audio,
                )
                fallback_metadata["first_language"] = (result or {}).get("language")
                keep_decision = dictation_result_keep_decision(
                    result,
                    text=text,
                    audio=audio,
                    sample_rate=SAMPLE_RATE,
                    allowed_languages=allowed_languages,
                    transcript_cleanup=transcript_cleanup,
                    audio_preparation=audio_preparation,
                )
                recent["primary"].update({
                    "clean_text": text,
                    "transcript_cleanup": transcript_cleanup,
                    "accepted": keep_decision.keep,
                })
                if keep_decision.keep:
                    recognized_text = text
                    fallback_metadata["salvage_reason"] = keep_decision.salvage_reason or None
                    if keep_decision.salvage_reason:
                        self._log(
                            "[dictation] cleaned transcript kept "
                            f"reason={keep_decision.salvage_reason} chars={len(text)}"
                        )
                    insert_started_at = time.monotonic()
                    kept = self._insert_then_hide_processing_hud(text, session_token=session_token)
                    if not self._dictation_session.is_current(session_token):
                        error = "session cancelled"
                        return
                    insert_elapsed += time.monotonic() - insert_started_at
                    self._log(f"[dictation] paste attempted chars={len(text)} ok={kept}")
                else:
                    fallback_language = dictation_fallback_asr_language(
                        language_mode,
                        result,
                        text=text,
                    )
                    fallback_profile = (
                        DICTATION_TRANSCRIBE_PROFILE_QUALITY
                        if transcription_profile != DICTATION_TRANSCRIBE_PROFILE_QUALITY
                        else transcription_profile
                    )
                    fallback_reason = None
                    if fallback_language:
                        fallback_reason = "language"
                    elif should_run_empty_quality_recovery(
                        transcription_profile,
                        result,
                        audio_duration_seconds=audio_metrics["audio_duration_seconds"],
                        active_seconds=audio_metrics["speech_activity_seconds"],
                    ):
                        fallback_reason = "empty_quality"
                    elif should_run_repetition_quality_recovery(
                        transcription_profile, result, text=text,
                        transcript_cleanup=transcript_cleanup,
                        audio_duration_seconds=audio_metrics["audio_duration_seconds"],
                        active_seconds=audio_metrics["speech_activity_seconds"],
                    ):
                        fallback_reason = "repetition_quality"
                    elif transcription_profile != DICTATION_TRANSCRIBE_PROFILE_QUALITY:
                        if should_run_short_fast_quality_fallback(
                            transcription_profile,
                            audio_metrics["audio_duration_seconds"],
                        ):
                            fallback_reason = "quality"
                        else:
                            self._log(
                                "[dictation] short fast quality fallback skipped "
                                f"audio_duration={audio_metrics['audio_duration_seconds']:.2f}s "
                                "reason=too_short "
                                f"min_duration={DICTATION_SHORT_FAST_QUALITY_FALLBACK_MIN_AUDIO_SECONDS:.2f}s"
                            )
                    if fallback_reason:
                        retry_without_prompt = (
                            transcription_profile != DICTATION_TRANSCRIBE_PROFILE_QUALITY
                            or fallback_reason in {"empty_quality", "repetition_quality"}
                        )
                        fallback_metadata["prompt_removed"] = retry_without_prompt and bool(initial_prompt)
                        if not complete_processing_hud:
                            complete_processing_hud = True
                        fallback_metadata["fallback_ran"] = True
                        fallback_metadata["fallback_language"] = fallback_language
                        fallback_metadata["fallback_profile"] = fallback_profile
                        fallback_metadata["fallback_reason"] = fallback_reason
                        fallback_metadata["final_profile"] = fallback_profile
                        if fallback_reason == "language":
                            self._log(
                                "[dictation] language fallback starting "
                                f"first_language={fallback_metadata['first_language'] or 'unknown'} "
                                f"fallback_language={fallback_language} "
                                f"profile={transcription_profile} "
                                f"fallback_profile={fallback_profile}"
                            )
                        elif fallback_reason in {"empty_quality", "repetition_quality"}:
                            self._log(
                                f"[dictation] {fallback_reason} fallback starting "
                                f"audio_duration={audio_metrics['audio_duration_seconds']:.2f}s "
                                f"active={audio_metrics['speech_activity_seconds']:.2f}s"
                            )
                        else:
                            self._log(
                                "[dictation] short fast quality fallback starting "
                                f"first_language={fallback_metadata['first_language'] or 'unknown'} "
                                f"profile={transcription_profile} "
                                f"fallback_profile={fallback_profile}"
                            )

                        if not self._dictation_session.run_if_current(
                            session_token, self._dictation_feedback.hide_processing,
                        ):
                            return
                        (
                            fallback_result,
                            fallback_kwargs,
                            fallback_asr_elapsed,
                        ) = run_dictation_asr(
                            profile=fallback_profile,
                            language_override=fallback_language,
                            without_prompt=retry_without_prompt,
                            recover_empty_quality=fallback_reason == "empty_quality",
                            recover_repetition=fallback_reason == "repetition_quality",
                            second_attempt=True,
                        )
                        recent["fallback"] = {
                            "profile": fallback_profile,
                            "request_kwargs": fallback_kwargs,
                            "result": fallback_result,
                        }
                        if not self._dictation_session.is_current(session_token):
                            error = "session cancelled"
                            return
                        transcribe_kwargs = fallback_kwargs
                        raw_text = fallback_result.get("text", "").strip()
                        (
                            fallback_text,
                            glossary_corrections,
                            transcript_cleanup,
                        ) = self._clean_transcribed_text(
                            raw_text,
                            result=fallback_result,
                            audio=audio,
                        )
                        fallback_metadata["fallback_result_language"] = (
                            fallback_result or {}
                        ).get("language")
                        keep_decision = dictation_result_keep_decision(
                            fallback_result,
                            text=fallback_text,
                            audio=audio,
                            sample_rate=SAMPLE_RATE,
                            allowed_languages=allowed_languages,
                            transcript_cleanup=transcript_cleanup,
                            audio_preparation=audio_preparation,
                        )
                        recent["fallback"].update({
                            "clean_text": fallback_text,
                            "transcript_cleanup": transcript_cleanup,
                            "accepted": keep_decision.keep,
                        })
                        if keep_decision.keep:
                            recognized_text = fallback_text
                            fallback_metadata["salvage_reason"] = (
                                keep_decision.salvage_reason or None
                            )
                            if keep_decision.salvage_reason:
                                self._log(
                                    "[dictation] cleaned fallback transcript kept "
                                    f"reason={keep_decision.salvage_reason} "
                                    f"chars={len(fallback_text)}"
                                )
                            result = fallback_result
                            text = fallback_text
                            insert_started_at = time.monotonic()
                            kept = self._insert_then_hide_processing_hud(text, session_token=session_token)
                            if not self._dictation_session.is_current(session_token):
                                error = "session cancelled"
                                return
                            insert_elapsed += time.monotonic() - insert_started_at
                            if kept and fallback_reason == "language":
                                self._log(
                                    "[dictation] language fallback inserted "
                                    f"chars={len(text)}"
                                )
                            elif kept and fallback_reason in {"empty_quality", "repetition_quality"}:
                                self._log(
                                    f"[dictation] {fallback_reason} fallback inserted "
                                    f"chars={len(text)}"
                                )
                            elif kept:
                                self._log(
                                    "[dictation] short fast quality fallback inserted "
                                    f"chars={len(text)}"
                                )
                        else:
                            result = fallback_result
                            text = fallback_text
                            if fallback_reason == "language":
                                self._log("[dictation] language fallback dropped result")
                            elif fallback_reason in {"empty_quality", "repetition_quality"}:
                                self._log(f"[dictation] {fallback_reason} fallback dropped result")
                            else:
                                self._log(
                                    "[dictation] short fast quality fallback dropped result"
                                )
                if not kept:
                    if keep_decision.keep:
                        issue = ("Paste failed", "Use Copy Last Dictation in the LWhis menu, then paste into your text field.")
                    else:
                        neutral_outcome = "unrecognized"
                        if fallback_metadata["fallback_reason"] == "empty_quality" and not raw_text:
                            quiet_issue = (
                                "No transcript returned",
                                "ASR returned no words after two decode passes; there is no text to copy. "
                                "The recording was queued for Last Dictation. "
                                "Try Large V3, then Settings > Retry Last Dictation.",
                            )
                            unrecognized_auto_hide_seconds = 2.0
                        self._log(
                            "[dictation] speech not recognized: "
                            + unrecognized_dictation_detail(
                                result, text, audio_duration=audio_metrics["audio_duration_seconds"],
                                fallback_ran=fallback_metadata["fallback_ran"],
                            )
                        )
            except Exception as e:
                error = str(e)
                issue = ("Transcription failed", str(e))
                print(f"[transcribe] {e}")
                self._log(f"[dictation] transcribe failed: {e}")
            finally:
                fallback_metadata["final_language"] = (result or {}).get("language")
                final_profile = fallback_metadata.get("final_profile") or transcription_profile
                final_decode_label = dictation_decode_label(
                    beam_available=beam_available,
                    profile=final_profile,
                )
                fallback_metadata["final_decode_label"] = final_decode_label
                def save_last_dictation():
                    self._save_last_dictation(
                        audio=captured_audio,
                        asr_audio_metrics=audio_metrics,
                        audio_trim=audio_trim_metrics,
                        transcribe_kwargs=transcribe_kwargs,
                        result=result,
                        raw_text=raw_text,
                        text=recognized_text,
                        transcript_cleanup=transcript_cleanup,
                        glossary_corrections=glossary_corrections,
                        kept=kept,
                        error=error or (issue[0] if issue else None),
                        decode_label=final_decode_label,
                        language_mode=language_mode,
                        model_key=model_key,
                        fallback_metadata=fallback_metadata,
                    )
                self._dictation_session.run_if_current(session_token, save_last_dictation)
                if (
                    self._dictation_session.is_current(session_token)
                    and processing_started_at is not None
                    and base_processing_seconds is not None
                    and expected_without_rewarm_seconds is not None
                    and expected_processing_seconds is not None
                ):
                    processing_elapsed = time.monotonic() - processing_started_at
                    observed_processing_seconds = observed_dictation_processing_seconds(
                        result,
                        route=asr.last_transcribe_route(),
                        fallback_seconds=primary_asr_elapsed,
                    )
                    observed_label = (
                        f"{observed_processing_seconds:.2f}s"
                        if observed_processing_seconds is not None else "unavailable"
                    )
                    previous_hud_scale = self._hud_processing_estimate_scale
                    rewarm_reason = rewarm_estimate.reason if rewarm_estimate else "warm"
                    self._update_processing_estimate_scale(
                        model_key=model_key,
                        language_mode=language_mode,
                        transcription_profile=transcription_profile,
                        audio_duration_seconds=audio_metrics["audio_duration_seconds"],
                        base_processing_seconds=base_processing_seconds,
                        actual_processing_seconds=observed_processing_seconds,
                        rewarm_reason=rewarm_reason,
                        fallback_ran=bool(fallback_metadata["fallback_ran"]),
                        error=error,
                    )
                    self._update_rewarm_extra_estimate(
                        expected_without_rewarm_seconds=expected_without_rewarm_seconds,
                        actual_processing_seconds=processing_elapsed,
                        rewarm_reason=rewarm_reason,
                        fallback_ran=bool(fallback_metadata["fallback_ran"]),
                    )
                    self._log(
                        "[dictation] transcribe completed "
                        f"elapsed={processing_elapsed:.2f}s "
                        f"asr_elapsed={primary_asr_elapsed + fallback_asr_elapsed:.2f}s "
                        f"primary_asr={primary_asr_elapsed:.2f}s "
                        f"fallback_asr={fallback_asr_elapsed:.2f}s "
                        f"insert_elapsed={insert_elapsed:.2f}s "
                        f"asr_route={asr.last_transcribe_route() or 'unknown'} "
                        f"audio_duration={audio_metrics['audio_duration_seconds']:.2f}s "
                        f"profile={transcription_profile} "
                        f"final_profile={final_profile} "
                        f"fallback_reason={fallback_metadata.get('fallback_reason') or 'none'} "
                        f"decode={decode_label} "
                        f"final_decode={final_decode_label} "
                        f"hud_expected={expected_processing_seconds:.2f}s "
                        f"hud_observed={observed_label} "
                        f"hud_rewarm_extra={rewarm_extra_seconds:.2f}s "
                        f"hud_rewarm_reason={rewarm_reason} "
                        f"hud_scale={previous_hud_scale:.2f}->{self._hud_processing_estimate_scale:.2f} "
                        f"kept={bool(kept)}"
                    )
            should_show_done = complete_processing_hud and kept and issue is None
        except Exception as exc:
            issue = ("Transcription failed", str(exc))
            self._log(f"[dictation] processing failed: {exc}")
        finally:
            if captured_audio is not None and self._dictation_session.is_current(session_token):
                recent["outcome"] = (
                    "inserted" if kept else "error" if issue else neutral_outcome or "not_recognized"
                )
                recent["issue"] = issue
                recent["fallback_metadata"] = fallback_metadata
                try:
                    self._save_recent_dictation(
                        audio=captured_audio,
                        audio_preparation=audio_preparation,
                        language_mode=language_mode,
                        record=recent,
                    )
                except Exception as exc:
                    self._log(f"[dictation] recent diagnostic scheduling failed: {exc}")

            def finish_current():
                self._processing = False
                self._dictation_feedback.hide_processing(
                    complete=should_show_done,
                    respect_second_attempt_minimum=True,
                )
                self._pending_state = "done" if should_show_done else "idle"
                if should_show_done:
                    timer = threading.Timer(0.8, self._finish_dictation_done, args=(session_token,))
                    timer.daemon = True
                    timer.start()
                if issue is not None:
                    self._report_dictation_issue(*issue)
                else:
                    if quiet_issue is not None:
                        self._report_dictation_issue(*quiet_issue, show_hud=False)
                    if neutral_outcome == "no_speech":
                        self._dictation_feedback.show_no_speech()
                    elif neutral_outcome == "unrecognized":
                        if unrecognized_auto_hide_seconds is None:
                            self._dictation_feedback.show_unrecognized()
                        else:
                            self._dictation_feedback.show_unrecognized(
                                auto_hide_seconds=unrecognized_auto_hide_seconds,
                            )

            self._dictation_session.finish_processing(
                session_token, done=should_show_done, callback=finish_current,
            )
            if kept:
                self._processed_requests_total += 1
                self._save_settings()

    def _finish_dictation_done(self, session_token):
        self._dictation_session.complete_done(
            session_token, lambda: setattr(self, "_pending_state", "idle"),
        )

    def _log(self, message):
        try:
            LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(LOG_FILE, "a") as f:
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                f.write(f"{timestamp} {message}\n")
        except Exception:
            pass

    def _save_recent_dictation(self, *, audio, audio_preparation, language_mode, record):
        if not self._dictation_debug_capture:
            return
        if audio_preparation is not None:
            for phase_name in ("primary", "fallback"):
                phase = record.get(phase_name)
                if phase is None or phase.get("accepted") is not False:
                    continue
                try:
                    phase["rejection_reason"] = dictation_rejection_reason(
                        phase["result"],
                        text=phase["clean_text"],
                        audio=audio_preparation.audio,
                        sample_rate=SAMPLE_RATE,
                        allowed_languages=dictation_allowed_result_languages(language_mode),
                        audio_preparation=audio_preparation,
                        transcript_cleanup=phase["transcript_cleanup"],
                    )
                except Exception as exc:
                    phase["rejection_reason"] = "diagnostic_unavailable"
                    self._log(f"[dictation] {phase_name} rejection diagnostic failed: {exc}")
                self._log(
                    f"[dictation] {phase_name} ASR rejected "
                    f"reason={phase['rejection_reason']} "
                    f"words={len(phase['clean_text'].split())}"
                )
        self._recent_dictation_store.save_async(
            audio=audio,
            sample_rate=SAMPLE_RATE,
            metadata=record,
        )

    def _save_last_dictation(
        self,
        *,
        audio,
        asr_audio_metrics,
        audio_trim,
        transcribe_kwargs,
        result,
        raw_text,
        text,
        transcript_cleanup,
        glossary_corrections,
        kept,
        error,
        decode_label,
        language_mode,
        model_key,
        fallback_metadata,
    ):
        self._last_dictation_text = text
        try:
            metadata = {
                "model_key": model_key,
                "language_mode": language_mode,
                "duration_seconds": len(audio) / float(SAMPLE_RATE),
                "kept_result": bool(kept),
                "error": error,
            }
            if self._dictation_debug_capture:
                try:
                    metadata.update(self._last_dictation_debug_metadata(
                        audio=audio, asr_audio_metrics=asr_audio_metrics, audio_trim=audio_trim,
                        transcribe_kwargs=transcribe_kwargs, result=result, raw_text=raw_text,
                        text=text, transcript_cleanup=transcript_cleanup,
                        glossary_corrections=glossary_corrections, decode_label=decode_label,
                        model_key=model_key, fallback_metadata=fallback_metadata,
                    ))
                except Exception as exc:
                    self._log(f"[dictation] Last Dictation debug details unavailable: {exc}")
            self._last_dictation_store.save_async(
                audio=audio,
                sample_rate=SAMPLE_RATE,
                text=text,
                metadata=metadata,
            )
            self._log("[dictation] Last Dictation save scheduled")
        except Exception as exc:
            self._report_dictation_issue("Last Dictation not saved", str(exc), show_hud=False)

    def _last_dictation_debug_metadata(
        self, *, audio, asr_audio_metrics, audio_trim, transcribe_kwargs, result,
        raw_text, text, transcript_cleanup, glossary_corrections, decode_label,
        model_key, fallback_metadata,
    ):
        return {
            "mode": "dictation",
            "model_repo": MODELS[model_key],
            "asr_route": asr.last_transcribe_route(),
            "backend": json_safe(whisper_backend.backend_info()),
            "decode_label": decode_label,
            "primary_decode_label": fallback_metadata.get("primary_decode_label"),
            "final_decode_label": fallback_metadata.get("final_decode_label") or decode_label,
            "transcription_profile": fallback_metadata.get("final_profile"),
            "primary_transcription_profile": fallback_metadata.get("primary_profile"),
            "transcribe_kwargs": json_safe(transcribe_kwargs),
            "audio_metrics": json_safe(
                dictation_audio_quality_metrics(audio, sample_rate=SAMPLE_RATE)
            ),
            "asr_audio_metrics": json_safe(asr_audio_metrics),
            "audio_trim": json_safe(audio_trim),
            "samples": len(audio),
            "prompt_glossary_terms": list(self._prompt_glossary_terms),
            "result_language": (result or {}).get("language"),
            "language_fallback": json_safe(fallback_metadata),
            "segments_count": len((result or {}).get("segments") or []),
            "raw_text": raw_text,
            "text": text,
            "transcript_cleanup": json_safe(transcript_cleanup),
            "glossary_corrections": json_safe(glossary_corrections),
            "text_length": len(text or ""),
            "result": json_safe(result or {}),
        }

    def _insert(self, text):
        self._last_dictation_text = text
        ok = paste_text(text, log=self._log, wait_for_clipboard_restore=False)
        if ok:
            cue_started_at = time.perf_counter()

            def log_text_pasted_cue(ok):
                self._log_startup_event(
                    "text pasted cue completed",
                    cue_elapsed_ms=(time.perf_counter() - cue_started_at) * 1000.0,
                    ok=bool(ok),
                )

            play_audio_cue_async(AUDIO_CUE_TEXT_PASTED, on_finished=log_text_pasted_cue)
        return bool(ok)

    def _insert_then_hide_processing_hud(self, text, *, session_token=None):
        inserted = False

        def insert():
            nonlocal inserted
            try:
                inserted = bool(self._insert(text))
                self._dictation_feedback.hide_processing(
                    respect_second_attempt_minimum=True,
                )
            finally:
                self._remember_dictation(text)

        current = self._dictation_session.run_if_current(session_token, insert)
        return current and inserted


def run_app(*, mode=APP_MODE_DICTATION):
    import AppKit
    AppKit.NSApplication.sharedApplication().setActivationPolicy_(
        AppKit.NSApplicationActivationPolicyAccessory
    )
    LWhisDictation(mode=mode).run()


if __name__ == "__main__":
    run_app()
