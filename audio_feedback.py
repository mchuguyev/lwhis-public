"""Small macOS sound cues for dictation feedback."""

import threading
import time

AUDIO_CUE_DICTATION_START = "dictation_start"
AUDIO_CUE_DICTATION_END = "dictation_end"
AUDIO_CUE_TEXT_PASTED = "text_pasted"
AUDIO_CUE_LONG_PROCESS_DONE = "long_process_done"
AUDIO_CUE_SEQUENCE_GAP_SECONDS = 0.03


_SOUND_SEQUENCE_BY_CUE = {
    AUDIO_CUE_DICTATION_START: ("Tink",),
    AUDIO_CUE_DICTATION_END: ("Tink", "Tink"),
    AUDIO_CUE_TEXT_PASTED: ("Pop",),
    AUDIO_CUE_LONG_PROCESS_DONE: ("Glass",),
}
_SOUND_CACHE = {}


def sound_names_for_cue(cue):
    return _SOUND_SEQUENCE_BY_CUE.get(cue, ("Tink",))


def sound_name_for_cue(cue):
    return sound_names_for_cue(cue)[0]


def _preload_sound(sound):
    try:
        sound.preload()
    except Exception:
        pass
    return sound


def _new_sound_for_name(name):
    from AppKit import NSSound

    sound = None
    try:
        sound = NSSound.alloc().initWithContentsOfFile_byReference_(
            f"/System/Library/Sounds/{name}.aiff",
            True,
        )
    except Exception:
        sound = None
    if not sound:
        sound = NSSound.soundNamed_(name)
        try:
            copied = sound.copy()
            if copied:
                sound = copied
        except Exception:
            pass
    if sound:
        return _preload_sound(sound)
    return None


def _sound_for_name(name, *, cache_key=None):
    key = cache_key if cache_key is not None else ("sound", name)
    if key in _SOUND_CACHE:
        return _SOUND_CACHE[key]
    try:
        sound = _new_sound_for_name(name)
        if sound:
            _SOUND_CACHE[key] = sound
        return sound
    except Exception:
        return None


def _sounds_for_cue(cue):
    return tuple(
        _sound_for_name(name, cache_key=("cue", cue, index, name))
        for index, name in enumerate(sound_names_for_cue(cue))
    )


def preload_audio_cues(cues=None):
    if cues is None:
        cues = (
            AUDIO_CUE_DICTATION_START,
            AUDIO_CUE_DICTATION_END,
            AUDIO_CUE_TEXT_PASTED,
            AUDIO_CUE_LONG_PROCESS_DONE,
        )
    else:
        cues = tuple(cues)
    return all(sound is not None for cue in cues for sound in _sounds_for_cue(cue))


def play_audio_cue(cue, *, sleep=time.sleep):
    try:
        from AppKit import NSBeep

        sounds = _sounds_for_cue(cue)
        for index, sound in enumerate(sounds):
            if sound:
                try:
                    sound.stop()
                    sound.setCurrentTime_(0.0)
                except Exception:
                    pass
                sound.play()
            else:
                NSBeep()
            if index < len(sounds) - 1:
                sleep(AUDIO_CUE_SEQUENCE_GAP_SECONDS)
        if not sounds:
            NSBeep()
    except Exception:
        return False
    return True


def play_audio_cue_async(cue, *, on_finished=None):
    def run_audio_cue():
        ok = play_audio_cue(cue)
        if on_finished is not None:
            try:
                on_finished(ok)
            except Exception:
                pass

    thread = threading.Thread(
        target=run_audio_cue,
        name=f"lwhis-audio-cue-{cue}",
        daemon=True,
    )
    thread.start()
    return thread
