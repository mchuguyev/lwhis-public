import unittest
import threading
import sys
import types
from unittest.mock import patch

import audio_feedback
from audio_feedback import (
    AUDIO_CUE_DICTATION_END,
    AUDIO_CUE_DICTATION_START,
    AUDIO_CUE_LONG_PROCESS_DONE,
    AUDIO_CUE_SEQUENCE_GAP_SECONDS,
    AUDIO_CUE_TEXT_PASTED,
    play_audio_cue,
    play_audio_cue_async,
    preload_audio_cues,
    sound_name_for_cue,
    sound_names_for_cue,
)


class AudioFeedbackTests(unittest.TestCase):
    def test_known_cues_have_sound_names(self):
        self.assertEqual(sound_name_for_cue(AUDIO_CUE_DICTATION_START), "Tink")
        self.assertEqual(sound_name_for_cue(AUDIO_CUE_DICTATION_END), "Tink")
        self.assertEqual(sound_names_for_cue(AUDIO_CUE_DICTATION_END), ("Tink", "Tink"))
        self.assertEqual(sound_names_for_cue(AUDIO_CUE_TEXT_PASTED), ("Pop",))
        self.assertEqual(sound_name_for_cue(AUDIO_CUE_TEXT_PASTED), "Pop")
        self.assertEqual(sound_name_for_cue(AUDIO_CUE_LONG_PROCESS_DONE), "Glass")
        self.assertEqual(AUDIO_CUE_SEQUENCE_GAP_SECONDS, 0.03)

    def test_unknown_cue_uses_fallback(self):
        self.assertEqual(sound_name_for_cue("unknown"), "Tink")

    def test_preload_allows_empty_cue_list(self):
        self.assertTrue(preload_audio_cues(cues=()))

    def test_text_pasted_cue_plays_pop(self):
        events = []

        class FakeSound:
            def __init__(self, name):
                self.name = name

            def stop(self):
                events.append(("stop", self.name))

            def setCurrentTime_(self, value):
                events.append(("rewind", self.name, value))

            def play(self):
                events.append(("play", self.name))

        fake_appkit = types.SimpleNamespace(
            NSBeep=lambda: events.append(("beep", None))
        )
        sounds = (FakeSound("Pop"),)

        with patch.dict(sys.modules, {"AppKit": fake_appkit}), patch(
            "audio_feedback._sounds_for_cue",
            return_value=sounds,
        ):
            ok = play_audio_cue(
                AUDIO_CUE_TEXT_PASTED,
                sleep=lambda seconds: events.append(("sleep", seconds)),
            )

        self.assertTrue(ok)
        self.assertEqual(
            events,
            [
                ("stop", "Pop"),
                ("rewind", "Pop", 0.0),
                ("play", "Pop"),
            ],
        )

    def test_dictation_end_cue_plays_double_tink_with_tight_step(self):
        events = []

        class FakeSound:
            def __init__(self, name):
                self.name = name

            def stop(self):
                events.append(("stop", self.name))

            def setCurrentTime_(self, value):
                events.append(("rewind", self.name, value))

            def play(self):
                events.append(("play", self.name))

        fake_appkit = types.SimpleNamespace(
            NSBeep=lambda: events.append(("beep", None))
        )
        sounds = (FakeSound("Tink"), FakeSound("Tink"))

        with patch.dict(sys.modules, {"AppKit": fake_appkit}), patch(
            "audio_feedback._sounds_for_cue",
            return_value=sounds,
        ):
            ok = play_audio_cue(
                AUDIO_CUE_DICTATION_END,
                sleep=lambda seconds: events.append(("sleep", seconds)),
            )

        self.assertTrue(ok)
        self.assertEqual(
            events,
            [
                ("stop", "Tink"),
                ("rewind", "Tink", 0.0),
                ("play", "Tink"),
                ("sleep", AUDIO_CUE_SEQUENCE_GAP_SECONDS),
                ("stop", "Tink"),
                ("rewind", "Tink", 0.0),
                ("play", "Tink"),
            ],
        )

    def test_repeated_cue_uses_distinct_sound_instances(self):
        events = []
        original_cache = dict(audio_feedback._SOUND_CACHE)
        audio_feedback._SOUND_CACHE.clear()

        class FakeSound:
            def __init__(self):
                self.path = None

            def initWithContentsOfFile_byReference_(self, path, by_reference):
                self.path = path
                events.append(("init", path, by_reference, id(self)))
                return self

            def preload(self):
                events.append(("preload", self.path, id(self)))

        class FakeNSSound:
            @staticmethod
            def alloc():
                return FakeSound()

        fake_appkit = types.SimpleNamespace(NSSound=FakeNSSound)

        try:
            with patch.dict(sys.modules, {"AppKit": fake_appkit}):
                sounds = audio_feedback._sounds_for_cue(AUDIO_CUE_DICTATION_END)
        finally:
            audio_feedback._SOUND_CACHE.clear()
            audio_feedback._SOUND_CACHE.update(original_cache)

        self.assertEqual(len(sounds), 2)
        self.assertIsNot(sounds[0], sounds[1])
        self.assertEqual(
            [event[0] for event in events],
            ["init", "preload", "init", "preload"],
        )

    def test_play_audio_cue_async_reports_completion(self):
        completed = threading.Event()
        results = []

        with patch("audio_feedback.play_audio_cue", return_value=True) as play:
            thread = play_audio_cue_async(
                AUDIO_CUE_DICTATION_END,
                on_finished=lambda ok: (results.append(ok), completed.set()),
            )
            thread.join(timeout=1.0)

        self.assertTrue(completed.is_set())
        self.assertEqual(results, [True])
        play.assert_called_once_with(AUDIO_CUE_DICTATION_END)


if __name__ == "__main__":
    unittest.main()
