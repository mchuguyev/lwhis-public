"""Passive source/build compatibility checks, outside the transcription path."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import subprocess
import time


ASR_PROTOCOL_VERSION = 1
CONTRACT_FILES = (
    "asr.py", "asr_client.py", "asr_models.py", "asr_server_process.py",
    "asr_transport.py", "common_package.py", "live_decode.py", "live_models.py",
    "whisper_backend.py", "vendor/mlx_whisper_beam/transcribe.py",
    "vendor/mlx_whisper_beam/timing.py",
)
ASR_RUNTIME_FILES = frozenset(CONTRACT_FILES + (
    "asr_server.py", "asr_scheduler.py", "asr_request_registry.py",
    "tools/lwhis_launcher.c",
))


def _fingerprint(files):
    digest = hashlib.sha256()
    for name, path in sorted(files):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def source_identity(root, *, product, common_root=None):
    """Hash runtime sources, not private Git history or user data.

    A public snapshot of the same tree gets the same build ID. Revision is only
    an optional display label; a source-only checkout is fully supported.
    """
    root = Path(root).resolve()
    common = Path(common_root) if common_root is not None else Path(__file__).resolve().parent
    common_files = [("lwhis_common/" + p.relative_to(common).as_posix(), p)
                    for p in common.rglob("*.py")]
    contract_files = [(name, root / name) for name in CONTRACT_FILES]
    runtime_files = [(p.relative_to(root).as_posix(), p) for p in root.glob("*.py")]
    for directory in ("vendor", "packaging/macos", "tools"):
        runtime_files.extend((p.relative_to(root).as_posix(), p)
                             for p in (root / directory).rglob("*")
                             if p.is_file() and p.suffix in {".py", ".c", ".m", ".h", ".plist", ".sh"})
    runtime_files.extend((p.name, p) for p in root.glob("requirements*.txt"))
    if product == "asr":
        runtime_files = [(name, path) for name, path in runtime_files
                         if name in ASR_RUNTIME_FILES or name.startswith("vendor/")
                         or name.startswith("requirements")]
    revision = None
    try:
        result = subprocess.run(["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"],
                                capture_output=True, text=True, timeout=1, check=False)
        if result.returncode == 0:
            revision = result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {
        "product": product,
        "protocol_version": ASR_PROTOCOL_VERSION,
        "build_id": _fingerprint(runtime_files + common_files),
        "contract_id": _fingerprint(contract_files + common_files),
        "revision": revision,
    }


def capture_runtime_identity(root, *, product):
    return {**source_identity(root, product=product), "pid": os.getpid(),
            "started_at": time.time()}


@dataclass(frozen=True)
class Compatibility:
    status: str
    detail: str

    @property
    def ready(self):
        return self.status == "ready"


def server_compatibility(health, expected, *, expected_server=None):
    if not isinstance(health, dict) or health.get("status") != "ok":
        return Compatibility("unavailable", "ASR server is unavailable.")
    running = health.get("runtime")
    if not isinstance(running, dict):
        return Compatibility("unknown", "ASR version is unknown; restart ASR when both apps are idle.")
    protocol = running.get("protocol_version")
    if type(protocol) is not int or protocol != expected.get("protocol_version"):
        return Compatibility("incompatible", "ASR protocol differs; update Dictation, Live and ASR together.")
    if not running.get("contract_id") or not running.get("build_id"):
        return Compatibility("unknown", "ASR build is unknown; restart ASR when both apps are idle.")
    if running["contract_id"] != expected.get("contract_id"):
        return Compatibility("mismatch", "ASR shared code differs; align sources and restart when idle.")
    if expected_server is not None and running["build_id"] != expected_server.get("build_id"):
        return Compatibility("restart", "ASR is running older code; restart when both apps are idle.")
    return Compatibility("ready", "ASR protocol and shared code match.")


def server_is_idle(health):
    """An observation, not a restart lock: clients can submit work immediately."""
    state = health.get("scheduler") if isinstance(health, dict) else None
    return (isinstance(state, dict) and state.get("running") is False
            and state.get("pending") == 0 and state.get("closed") is False)
