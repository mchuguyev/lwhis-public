"""Exercise both product consumers against one isolated, injected ASR server."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

from asr_server import create_asr_http_server
from tests.test_asr_server import FakeBackend, _running_server


ROOT = Path(__file__).resolve().parents[1]
SPOKEN_TEXT = "Thanks for watching."
PHANTOM_TEXT = "ProductName GlossaryTerm."

CONSUMER_SCRIPT = r'''
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import wave

import numpy as np
import asr
from asr_client import ASRClient
import asr_audio_filter as shim
import lwhis_common.asr_audio_filter as common
import menu_design

endpoint, product, transport, source, scenario = sys.argv[1:]
assert Path(menu_design.__file__).resolve().parent == Path.cwd().resolve()
assert shim.prepare_audio_for_asr is common.prepare_audio_for_asr
audio = np.zeros(64000, dtype=np.float32)
t = np.arange(32000, dtype=np.float32) / 16000.0
audio[:32000] = np.sin(2 * np.pi * 440 * t) * 0.04
if scenario == "density":
    audio[-3200:] = np.sin(2 * np.pi * 440 * t[:3200]) * 0.04
client = ASRClient(endpoint, transport_mode=transport, timeout=5)
sent, raw_results = [], []

def forbid_local_fallback():
    raise AssertionError("Cross-product requests must stay on the shared server")

asr._default_backend = forbid_local_fallback

def decode(request):
    request = replace(request, request_id=f"compat-{product}-{source}-{transport}")
    sent.append({"sample_rate": request.sample_rate, "priority": request.priority,
                 "samples": len(request.audio), "options": dict(request.options)})
    result = asr.transcribe(request, client=client, use_server=True,
                            ensure_server_running=lambda: True)
    assert asr.last_transcribe_route() == "server"
    assert result["_transport"]["mode"] == transport
    raw_results.append(result)
    return result

try:
    if product == "dictation":
        from dictation_quality import (dictation_transcribe_request,
                                      dictation_result_keep_decision,
                                      prepare_dictation_audio_for_asr)
        preparation = prepare_dictation_audio_for_asr(audio, sample_rate=16000)
        assert preparation.should_transcribe
        assert not prepare_dictation_audio_for_asr(np.zeros_like(audio), sample_rate=16000).should_transcribe
        request = dictation_transcribe_request(preparation.audio, model_repo="compatibility-model",
                                               sample_rate=16000, initial_prompt="ProductName GlossaryTerm")
        for _ in range(2):
            result = decode(request)
            trim = shim.trim_trailing_unsupported_segment(result, audio=preparation.audio,
                                                          profile=shim.ASR_AUDIO_PROFILE_DICTATION)
            metadata = shim.trailing_transcript_segment_trim_metadata(trim)
            cleaned_tail = shim.result_after_segment_trim(result, metadata, text=trim.text)
            clean = shim.filter_unsupported_transcript_segments(
                cleaned_tail, audio=preparation.audio,
                profile=shim.ASR_AUDIO_PROFILE_DICTATION, density_only=True,
            )
            decision = dictation_result_keep_decision(
                result, text=clean["text"], audio=preparation.audio, sample_rate=16000,
                transcript_cleanup={"trailing_segment": metadata,
                                    "segment_filter": clean.get("_segment_cleanup", {})},
            )
            assert decision.keep
    else:
        from live_audio_pipeline import LiveAudioPipeline, pcm16
        from live_transcriber import prepare_live_audio_for_asr
        pipeline = LiveAudioPipeline({"include_input": True, "include_microphone": True,
                                      "microphone_mode": "smart_add", "noise_reduction_enabled": False})
        mixed = pcm16(pipeline.process(audio, np.zeros_like(audio)).audio).astype(np.float32) / 32768.0
        preparation = prepare_live_audio_for_asr(mixed, sample_rate=16000)
        assert preparation.should_transcribe
        assert not prepare_live_audio_for_asr(np.zeros_like(mixed), sample_rate=16000).should_transcribe
        if source == "offline":
            from offline_transcription import SpeechRegion, transcribe_offline_regions
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "audio.wav"
                with wave.open(str(path), "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    wav.writeframes(pcm16(mixed).tobytes())
                for _ in range(2):
                    segments = transcribe_offline_regions(
                        audio_path=path, regions=[SpeechRegion(0.0, 4.0)],
                        model_repo="compatibility-model", language_code="en",
                        decode_mode="beam-3",
                        initial_prompt="ProductName GlossaryTerm", transcribe_request_func=decode,
                    )
                    clean = {"text": " ".join(segment["text"] for segment in segments), "segments": segments}
        else:
            from live_transcriber import LiveTranscriber
            transcriber = LiveTranscriber.__new__(LiveTranscriber)
            transcriber._accumulator = SimpleNamespace(sample_rate=16000)
            transcriber._transcribe_request = decode
            settings = {"decode_mode": "beam-3", "model_repo": "compatibility-model",
                        "language": "en", "initial_prompt": "ProductName GlossaryTerm"}
            for _ in range(2):
                clean = transcriber._transcribe_audio_request(preparation.audio, settings=settings,
                                                              priority="high", source=source)
    assert clean["text"] == "Thanks for watching.", clean
    assert len(clean["segments"]) == 1, clean
    assert all(len(result["segments"]) == 2 for result in raw_results)
    print(json.dumps({"text": clean["text"], "sent": sent}))
finally:
    client.close()
'''


class CompatibilityBackend(FakeBackend):
    def transcribe(self, *args, **kwargs):
        super().transcribe(*args, **kwargs)
        return {
            "text": SPOKEN_TEXT + " " + PHANTOM_TEXT,
            "language": "en",
            "segments": [
                {"start": 0.0, "end": 2.0, "text": SPOKEN_TEXT,
                 "no_speech_prob": 0.01, "compression_ratio": 1.0},
                {"start": 3.0, "end": 3.5, "text": PHANTOM_TEXT,
                 "no_speech_prob": 0.99, "compression_ratio": 4.0},
            ],
        }


class DensityCompatibilityBackend(CompatibilityBackend):
    def transcribe(self, *args, **kwargs):
        result = super().transcribe(*args, **kwargs)
        result["segments"][-1].update(start=3.8, end=4.0, no_speech_prob=0.01, compression_ratio=1.0)
        return result


class ASRCrossProductCompatibilityTests(unittest.TestCase):
    def _live_root(self):
        configured = os.environ.get("LWHIS_LIVE_ROOT")
        root = Path(configured).expanduser() if configured else ROOT.parent / "lwhis-live"
        if not (root / "live_transcriber.py").is_file():
            if configured:
                self.fail(f"LWHIS_LIVE_ROOT is not a Live source checkout: {root}")
            self.skipTest("Companion Live source checkout is not available")
        return root

    def _check_consumer(self, root, product, source, *, scenario="silence"):
        backend = DensityCompatibilityBackend() if scenario == "density" else CompatibilityBackend()
        python = root / "venv" / "bin" / "python"
        python = str(python) if python.is_file() else sys.executable
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["LWHIS_COMMON_ROOT"] = str(ROOT)
        with patch("asr_server._clear_mlx_cache"), \
                _running_server(create_asr_http_server(backend=backend)) as endpoint:
            for transport in ("binary", "json_base64"):
                with self.subTest(product=product, source=source, transport=transport):
                    completed = subprocess.run(
                        [python, "-c", CONSUMER_SCRIPT, endpoint, product, transport, source, scenario],
                        cwd=root, env=env, capture_output=True, text=True, timeout=15,
                    )
                    self.assertEqual(completed.returncode, 0, completed.stderr)
                    payload = json.loads(completed.stdout)
                    self.assertEqual(payload["text"], SPOKEN_TEXT)
                    self.assertEqual(len(payload["sent"]), 2)
                    expected_priority = "bulk" if source == "offline" else "high"
                    for request in payload["sent"]:
                        self.assertEqual(request["sample_rate"], 16000)
                        self.assertEqual(request["priority"], expected_priority)
                        self.assertGreaterEqual(request["samples"], 32000)
                        self.assertEqual(request["options"]["temperature"], 0.0)
        # Each pair uses one stable request ID: retries must not repeat inference.
        self.assertEqual(len(backend.calls), 2)
        for args, kwargs in backend.calls:
            self.assertEqual(args[0].dtype, np.float32)
            self.assertTrue(np.isfinite(args[0]).all())
            self.assertEqual(kwargs["path_or_hf_repo"], "compatibility-model")
            self.assertEqual(kwargs["beam_size"], 3)

    def test_dictation_quality_path_uses_current_shared_server(self):
        self._check_consumer(ROOT, "dictation", "dictation")

    def test_live_streaming_and_local_agreement_use_current_shared_server(self):
        root = self._live_root()
        for source in ("live", "local_agreement", "stabilizer"):
            self._check_consumer(root, "live", source)

    def test_live_offline_path_uses_current_shared_server(self):
        self._check_consumer(self._live_root(), "live", "offline")

    def test_dictation_quality_path_removes_dense_weak_segment(self):
        self._check_consumer(ROOT, "dictation", "dictation", scenario="density")

    def test_live_streaming_and_refinement_remove_dense_weak_segment(self):
        root = self._live_root()
        for source in ("live", "local_agreement", "stabilizer"):
            self._check_consumer(root, "live", source, scenario="density")

    def test_live_offline_path_removes_dense_weak_segment(self):
        self._check_consumer(self._live_root(), "live", "offline", scenario="density")
