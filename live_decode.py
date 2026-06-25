"""Single source of truth for live transcription decode modes."""

from dataclasses import dataclass


LIVE_DECODE_GREEDY = "greedy"
LIVE_DECODE_BEAM_2 = "beam-2"
LIVE_DECODE_BEAM_3 = "beam-3"
LIVE_DECODE_BEAM_5 = "beam-5-experimental"
DEFAULT_LIVE_DECODE = LIVE_DECODE_GREEDY


@dataclass(frozen=True)
class LiveDecodeMode:
    key: str
    label: str
    short_label: str
    description: str
    beam_size: int | None = None
    experimental: bool = False


LIVE_DECODE_MODES = {
    LIVE_DECODE_GREEDY: LiveDecodeMode(
        key=LIVE_DECODE_GREEDY,
        label="Greedy",
        short_label="Greedy",
        description="Fast deterministic decode.",
    ),
    LIVE_DECODE_BEAM_2: LiveDecodeMode(
        key=LIVE_DECODE_BEAM_2,
        label="Beam 2",
        short_label="Beam 2",
        description="Two-path beam search; first accurate default.",
        beam_size=2,
    ),
    LIVE_DECODE_BEAM_3: LiveDecodeMode(
        key=LIVE_DECODE_BEAM_3,
        label="Beam 3",
        short_label="Beam 3",
        description="Heavier beam search; useful for manual comparison.",
        beam_size=3,
    ),
    LIVE_DECODE_BEAM_5: LiveDecodeMode(
        key=LIVE_DECODE_BEAM_5,
        label="Beam 5 experimental",
        short_label="Beam 5",
        description="Experimental high-cost beam search.",
        beam_size=5,
        experimental=True,
    ),
}


def normalize_live_decode(value):
    if value in LIVE_DECODE_MODES:
        return value
    return DEFAULT_LIVE_DECODE


def decode_mode_from_beam_size(value):
    if value is None:
        return LIVE_DECODE_GREEDY
    for key, mode in LIVE_DECODE_MODES.items():
        if mode.beam_size == value:
            return key
    return DEFAULT_LIVE_DECODE


def active_decode_mode(requested_mode, beam_available):
    requested = normalize_live_decode(requested_mode)
    if requested == LIVE_DECODE_GREEDY:
        return requested
    if beam_available:
        return requested
    return LIVE_DECODE_GREEDY


def transcribe_decode_kwargs(mode, *, beam_available=True):
    active = active_decode_mode(mode, beam_available)
    beam_size = LIVE_DECODE_MODES[active].beam_size
    if beam_size is None:
        return {}
    return {"beam_size": beam_size}


def decode_unavailable_reason(requested_mode, *, beam_available):
    requested = normalize_live_decode(requested_mode)
    if requested != LIVE_DECODE_GREEDY and not beam_available:
        return "Beam Search unavailable; using Greedy."
    return ""


def decode_diagnostics_label(requested_mode, active_mode=None, *, beam_available=True):
    requested = normalize_live_decode(requested_mode)
    active = normalize_live_decode(active_mode or active_decode_mode(requested, beam_available))
    label = LIVE_DECODE_MODES[active].short_label
    if requested != active:
        return f"{label} (Beam unavailable)"
    return label


def live_decode_options(*, beam_available=True):
    options = []
    for key, mode in LIVE_DECODE_MODES.items():
        enabled = bool(beam_available) or mode.beam_size is None
        label = mode.label
        if not enabled:
            label = f"{label} (unavailable)"
        options.append({
            "value": key,
            "label": label,
            "enabled": enabled,
            "description": mode.description,
            "experimental": mode.experimental,
        })
    return options
