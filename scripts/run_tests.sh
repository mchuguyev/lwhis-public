#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
COMMON_ROOT="${LWHIS_COMMON_ROOT:-$ROOT}"

venv/bin/python -m unittest discover
venv/bin/python -m py_compile \
  "$COMMON_ROOT/lwhis_common/asr_audio_filter.py" \
  app_dictation.py dictation_app.py app_paths.py app_settings.py \
  asr.py asr_client.py asr_server.py asr_scheduler.py asr_request_registry.py asr_server_process.py asr_transport.py \
  audio_capture.py audio_duck.py audio_feedback.py audio_mix.py \
  dictation_capture.py dictation_capture_process.py dictation_capture_worker.py dictation_debug.py dictation_device_query.py dictation_feedback.py dictation_processing_estimate.py dictation_quality.py dictation_restart.py dictation_session.py \
  input_devices.py keyboard_state.py last_dictation.py pasteboard.py dictation_paste_hotkey.py whisper_backend.py
venv/bin/python tools/check_shared_drift.py --allow-missing-sibling
