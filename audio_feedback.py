"""Small macOS sound cues for dictation and long processing completion."""

AUDIO_CUE_DICTATION_START = "dictation_start"
AUDIO_CUE_DICTATION_END = "dictation_end"
AUDIO_CUE_LONG_PROCESS_DONE = "long_process_done"


_SOUND_BY_CUE = {
    AUDIO_CUE_DICTATION_START: "Tink",
    AUDIO_CUE_DICTATION_END: "Pop",
    AUDIO_CUE_LONG_PROCESS_DONE: "Glass",
}
_SOUND_CACHE = {}


def sound_name_for_cue(cue):
    return _SOUND_BY_CUE.get(cue, "Tink")


def _sound_for_cue(cue):
    if cue in _SOUND_CACHE:
        return _SOUND_CACHE[cue]
    try:
        from AppKit import NSSound

        sound = NSSound.soundNamed_(sound_name_for_cue(cue))
        if sound:
            try:
                sound.preload()
            except Exception:
                pass
            _SOUND_CACHE[cue] = sound
        return sound
    except Exception:
        return None


def preload_audio_cues(cues=None):
    if cues is None:
        cues = (
            AUDIO_CUE_DICTATION_START,
            AUDIO_CUE_DICTATION_END,
            AUDIO_CUE_LONG_PROCESS_DONE,
        )
    else:
        cues = tuple(cues)
    return all(_sound_for_cue(cue) is not None for cue in cues)


def play_audio_cue(cue):
    try:
        from AppKit import NSBeep

        sound = _sound_for_cue(cue)
        if sound:
            try:
                sound.stop()
                sound.setCurrentTime_(0.0)
            except Exception:
                pass
            sound.play()
        else:
            NSBeep()
    except Exception:
        return False
    return True
