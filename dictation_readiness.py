"""User-invoked, read-only Dictation readiness diagnostics."""

from dataclasses import dataclass
import json
import os
from pathlib import Path

from asr_client import ASRClient, ASRClientError
from asr_server_process import asr_server_endpoint, resolve_server_root
from dictation_capture_process import query_devices_with_worker
from dictation_input import resolve_input_identity
from lwhis_common.runtime_identity import source_identity, server_compatibility, server_is_idle
from pasteboard import is_accessibility_trusted


READINESS_KEYS = ("Microphone", "Input", "Paste", "Model", "ASR", "Build")


@dataclass(frozen=True)
class ReadinessItem:
    name: str
    state: str
    detail: str

    @property
    def title(self):
        return f"{self.name}: {self.state}"


def microphone_authorization():
    import objc

    objc.loadBundle("AVFoundation", {}, bundle_path="/System/Library/Frameworks/AVFoundation.framework")
    return int(objc.lookUpClass("AVCaptureDevice").authorizationStatusForMediaType_("soun"))


def model_is_cached(model_repo):
    from huggingface_hub import try_to_load_from_cache

    def cached_file(name):
        value = try_to_load_from_cache(model_repo, name)
        return Path(value) if isinstance(value, str) and Path(value).is_file() else None

    config = cached_file("config.json")
    weights = cached_file("weights.safetensors") or cached_file("weights.npz")
    if config is None or weights is None or weights.stat().st_size == 0:
        return False
    return isinstance(json.loads(config.read_text()), dict)


def input_readiness(payload, selected_index, input_device=None):
    devices = payload["devices"]
    index = payload.get("default_input") if selected_index is None else selected_index
    if input_device is not None:
        index = resolve_input_identity(devices, input_device)
    if type(index) is not int or index < 0 or index >= len(devices):
        return ReadinessItem("Input", "Unavailable", "Choose an available microphone in Settings > Input.")
    device = devices[index]
    if device.get("max_input_channels", 0) <= 0:
        return ReadinessItem("Input", "Unavailable", "Selected device has no input channels. Check Settings > Input.")
    return ReadinessItem("Input", "Available", str(device.get("name") or "System default input"))


def collect_readiness(*, app_root, running_identity, model_repo, input_index, worker_command,
                      input_device=None,
                      microphone_check=microphone_authorization, paste_check=is_accessibility_trusted,
                      model_check=model_is_cached, device_query=query_devices_with_worker,
                      identity_reader=source_identity, client_factory=ASRClient):
    """Never capture audio, prompt permissions, start ASR, decode or change models."""
    items = []

    def check(name, probe):
        try:
            items.append(probe())
        except Exception as exc:
            items.append(ReadinessItem(name, "Unknown", f"Check failed: {exc}"))

    def microphone():
        status = microphone_check()
        if status == 3:
            return ReadinessItem("Microphone", "Allowed", "Microphone permission is granted; no audio was recorded.")
        if status in (0, 1, 2):
            return ReadinessItem("Microphone", "Permission needed",
                                 "Allow LWhis Dictation in System Settings > Privacy & Security > Microphone.")
        return ReadinessItem("Microphone", "Unknown", "macOS did not report a recognized authorization state.")

    check("Microphone", microphone)
    check("Input", lambda: input_readiness(device_query(
        command=worker_command, timeout_seconds=2, include_default_input=True), input_index, input_device))
    check("Paste", lambda: ReadinessItem("Paste", "Allowed", "Accessibility permission is granted; paste was not attempted.")
          if paste_check() else ReadinessItem("Paste", "Permission needed",
                                             "Use Accessibility Permission in the main menu, then restart Dictation."))
    check("Model", lambda: ReadinessItem("Model", "Cached", f"{model_repo}: files are cached; no inference was run.")
          if model_check(model_repo) else ReadinessItem("Model", "Not cached",
                                                       f"{model_repo}: restart Dictation online to finish model setup."))

    def server():
        if os.environ.get("LWHIS_ASR_DISABLE_SERVER", "").strip().lower() in {"1", "true", "yes", "on"}:
            return ReadinessItem("ASR", "Local mode", "Shared server is disabled; Dictation uses its local backend.")
        client = client_factory(asr_server_endpoint(), timeout=1)
        try:
            health = client.health()
        except ASRClientError as exc:
            return ReadinessItem("ASR", "Unavailable", f"Restart Dictation when idle to reconnect. {exc}")
        finally:
            client.close()
        if running_identity is None:
            return ReadinessItem("ASR", "Unknown", "Dictation startup identity is unavailable; restart after checking sources.")
        expected_server = identity_reader(resolve_server_root(app_root), product="asr")
        result = server_compatibility(health, running_identity, expected_server=expected_server)
        if result.ready:
            state = "Compatible" if server_is_idle(health) else "Compatible, busy"
            return ReadinessItem("ASR", state, result.detail + " No model was loaded or changed.")
        return ReadinessItem("ASR", result.status.title(), result.detail)

    check("ASR", server)

    def build():
        current = identity_reader(app_root, product="dictation")
        if running_identity is None:
            return ReadinessItem("Build", "Unknown", "Startup identity is unavailable. Restart Dictation after checking sources.")
        running_id = running_identity["build_id"]
        if running_id != current["build_id"]:
            return ReadinessItem("Build", "Restart needed",
                                 f"Running {running_id[:12]}, source {current['build_id'][:12]}. Restart Dictation when idle.")
        return ReadinessItem("Build", running_id[:12], "Running Dictation sources match the files on disk.")

    check("Build", build)
    return tuple(items)


def readiness_details(items):
    return "\n".join(f"{item.title}\n{item.detail}" for item in items)
