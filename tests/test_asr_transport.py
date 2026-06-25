import unittest

import numpy as np

from asr import ASR_PRIORITY_HIGH, TranscribeRequest


class ASRTransportTests(unittest.TestCase):
    def test_round_trips_float32_audio_request(self):
        from asr_transport import request_from_payload, request_to_payload

        audio = np.array([0.0, 0.25, -0.5], dtype=np.float32)
        request = TranscribeRequest(
            audio=audio,
            model_repo="repo",
            sample_rate=16000,
            language="en",
            decode_mode="beam-3",
            initial_prompt="Use Anthropic.",
            priority=ASR_PRIORITY_HIGH,
            request_id="req-1",
            options={"temperature": 0.0, "condition_on_previous_text": False},
        )

        restored = request_from_payload(request_to_payload(request))

        self.assertEqual(restored.model_repo, "repo")
        self.assertEqual(restored.sample_rate, 16000)
        self.assertEqual(restored.language, "en")
        self.assertEqual(restored.decode_mode, "beam-3")
        self.assertEqual(restored.initial_prompt, "Use Anthropic.")
        self.assertEqual(restored.priority, ASR_PRIORITY_HIGH)
        self.assertEqual(restored.request_id, "req-1")
        self.assertEqual(restored.options["temperature"], 0.0)
        np.testing.assert_array_equal(restored.audio, audio)

    def test_round_trips_local_path_audio_request(self):
        from asr_transport import request_from_payload, request_to_payload

        request = TranscribeRequest(
            audio="/tmp/audio.wav",
            model_repo="repo",
            priority="bulk",
        )

        restored = request_from_payload(request_to_payload(request))

        self.assertEqual(restored.audio, "/tmp/audio.wav")
        self.assertEqual(restored.model_repo, "repo")
        self.assertEqual(restored.priority, "bulk")

    def test_result_payload_is_json_safe(self):
        from asr_transport import result_from_payload, result_to_payload

        result = {
            "text": "hello",
            "segments": [
                {
                    "start": np.float32(0.0),
                    "end": np.float64(1.25),
                    "text": "hello",
                }
            ],
        }

        restored = result_from_payload(result_to_payload(result))

        self.assertEqual(restored["segments"][0]["start"], 0.0)
        self.assertEqual(restored["segments"][0]["end"], 1.25)


if __name__ == "__main__":
    unittest.main()
