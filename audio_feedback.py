"""Small macOS sound cues for dictation and long processing completion."""

AUDIO_CUE_DICTATION_START = "dictation_start"
AUDIO_CUE_DICTATION_END = "dictation_end"
AUDIO_CUE_LONG_PROCESS_DONE = "long_process_done"


_SOUND_BY_CUE = {
    AUDIO_CUE_DICTATION_START: "Tink",
    AUDIO_CUE_DICTATION_END: "Pop",
    AUDIO_CUE_LONG_PROCESS_DONE: "Glass",
}


def sound_name_for_cue(cue):
    return _SOUND_BY_CUE.get(cue, "Tink")


def play_audio_cue(cue):
    name = sound_name_for_cue(cue)
    try:
        from AppKit import NSBeep, NSSound

        sound = NSSound.soundNamed_(name)
        if sound:
            sound.play()
        else:
            NSBeep()
    except Exception:
        return False
    return True
