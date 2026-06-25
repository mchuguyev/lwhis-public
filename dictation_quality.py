"""Single source of truth for ordinary dictation transcription quality."""

from asr import ASR_PRIORITY_HIGH, TranscribeRequest
from asr_models import DEFAULT_MODEL_KEY
from live_decode import LIVE_DECODE_BEAM_3, decode_diagnostics_label, transcribe_decode_kwargs


DICTATION_MODEL_KEY = DEFAULT_MODEL_KEY
DICTATION_DECODE_MODE = LIVE_DECODE_BEAM_3


def dictation_transcribe_options():
    return {
        "temperature": 0.0,
        "condition_on_previous_text": False,
        "no_speech_threshold": 0.65,
        "hallucination_silence_threshold": 1.0,
    }


def dictation_transcribe_request(audio, *, model_repo, sample_rate=None, initial_prompt=None):
    return TranscribeRequest(
        audio=audio,
        model_repo=model_repo,
        sample_rate=sample_rate,
        language=None,
        decode_mode=DICTATION_DECODE_MODE,
        initial_prompt=initial_prompt,
        priority=ASR_PRIORITY_HIGH,
        options=dictation_transcribe_options(),
    )


def dictation_transcribe_kwargs(*, beam_available=True, initial_prompt=None):
    kwargs = {
        "language": None,
        "temperature": 0.0,
        "condition_on_previous_text": False,
        "initial_prompt": initial_prompt,
        "no_speech_threshold": 0.65,
        "hallucination_silence_threshold": 1.0,
    }
    kwargs.update(
        transcribe_decode_kwargs(
            DICTATION_DECODE_MODE,
            beam_available=beam_available,
        )
    )
    return kwargs


def dictation_decode_label(*, beam_available=True):
    return decode_diagnostics_label(
        DICTATION_DECODE_MODE,
        beam_available=beam_available,
    )
