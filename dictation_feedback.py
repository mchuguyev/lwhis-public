"""Best-effort visual feedback for ordinary dictation states."""

import math
import threading
import time

from appkit_ui import on_main_thread
from dictation_language import DICTATION_LANGUAGE_ENGLISH, dictation_language_flag


HUD_WIDTH = 188.0
HUD_LISTENING_TIMER_WIDTH = 224.0
HUD_HEIGHT = 30.0
HUD_ERROR_WIDTH = 360.0
HUD_ERROR_HEIGHT = 88.0
HUD_GAP = 8.0
HUD_MIN_WIDTH = 112.0
HUD_HORIZONTAL_PADDING = 12.0
HUD_TRAILING_PADDING = HUD_HORIZONTAL_PADDING * 1.3
HUD_TIMER_LABEL_MIN_WIDTH = 32.0
HUD_TIMER_LABEL_GAP = 8.0
HUD_PULSE_INTERVAL_SECONDS = 0.05
HUD_PULSE_STEPS = 32
HUD_BACKGROUND_FILL_INSET = 2.0
HUD_BACKGROUND_PROGRESS_CAP = 0.99
HUD_COMPLETION_HOLD_SECONDS = 0.0
HUD_PROCESSING_DEFAULT_EXPECTED_SECONDS = 6.0
HUD_PROCESSING_MIN_EXPECTED_SECONDS = 1.0
HUD_PROCESSING_MAX_EXPECTED_SECONDS = 90.0
HUD_PROCESSING_ESTIMATE_SCALE_MIN = 0.75
HUD_PROCESSING_ESTIMATE_SCALE_MAX = 1.35
HUD_PROCESSING_ESTIMATE_SCALE_SMOOTHING = 0.35
HUD_HIDE_WAIT_SECONDS = 0.25
HUD_INFO_SECONDS = 0.7
HUD_SECOND_ATTEMPT_MIN_VISIBLE_SECONDS = 0.25
HUD_STATE_LISTENING = "listening"
HUD_STATE_PREPARING = "preparing"
HUD_STATE_PROCESSING = "processing"
HUD_STATE_QUEUING = "queuing"
HUD_STATE_SECOND_ATTEMPT = "second_attempt"
HUD_STATE_RESTARTING = "restarting"
HUD_STATE_LOADING = "loading"
HUD_STATE_ERROR = "error"
HUD_STATE_NO_SPEECH = "no_speech"
HUD_STATE_UNRECOGNIZED = "unrecognized"
HUD_LABELS = {
    HUD_STATE_LISTENING: "🎙 Listening...",
    HUD_STATE_PREPARING: "⏳ Preparing...",
    HUD_STATE_PROCESSING: "✍️ Transcribing...",
    HUD_STATE_QUEUING: "⏳ Queuing...",
    HUD_STATE_SECOND_ATTEMPT: "✍️ Second attempt...",
    HUD_STATE_RESTARTING: "🎙 Restarting...",
    HUD_STATE_LOADING: "🎙 Loading...",
    HUD_STATE_ERROR: "Dictation failed",
    HUD_STATE_NO_SPEECH: "No speech heard",
    HUD_STATE_UNRECOGNIZED: "Speech not recognized",
}
HUD_INFO_STYLE = {
    "background": (0.16, 0.28, 0.29, 0.94),
    "background_pulse": (0.16, 0.28, 0.29, 0.94),
    "border": (0.45, 0.65, 0.62, 0.78),
    "border_pulse": (0.45, 0.65, 0.62, 0.78),
}
HUD_STYLES = {
    HUD_STATE_NO_SPEECH: HUD_INFO_STYLE,
    HUD_STATE_UNRECOGNIZED: HUD_INFO_STYLE,
    HUD_STATE_ERROR: {
        "background": (0.48, 0.10, 0.12, 0.96),
        "background_pulse": (0.60, 0.15, 0.17, 0.96),
        "border": (0.92, 0.40, 0.42, 0.85),
        "border_pulse": (1.00, 0.65, 0.65, 0.95),
    },
    HUD_STATE_LISTENING: {
        "background": (0.08, 0.30, 0.44, 0.94),
        "background_pulse": (0.12, 0.42, 0.62, 0.96),
        "border": (0.28, 0.58, 0.76, 0.72),
        "border_pulse": (0.55, 0.82, 0.96, 0.95),
    },
    HUD_STATE_PROCESSING: {
        "background": (0.30, 0.22, 0.42, 0.94),
        "background_pulse": (0.48, 0.34, 0.72, 0.97),
        "border": (0.64, 0.50, 0.92, 0.72),
        "border_pulse": (0.88, 0.76, 1.00, 0.98),
        "background_progress_base": (0.58, 0.43, 0.84, 0.98),
        "background_progress_fill": (0.39, 0.28, 0.68, 0.98),
    },
    HUD_STATE_RESTARTING: {
        "background": (0.58, 0.34, 0.03, 0.94),
        "background_pulse": (0.82, 0.49, 0.08, 0.97),
        "border": (1.00, 0.73, 0.23, 0.78),
        "border_pulse": (1.00, 0.89, 0.48, 0.98),
    },
    HUD_STATE_LOADING: {
        "background": (0.08, 0.30, 0.20, 0.94),
        "background_pulse": (0.13, 0.44, 0.30, 0.96),
        "border": (0.32, 0.70, 0.50, 0.72),
        "border_pulse": (0.62, 0.92, 0.72, 0.95),
    },
}
HUD_STYLES[HUD_STATE_SECOND_ATTEMPT] = HUD_STYLES[HUD_STATE_PROCESSING]
HUD_STYLES[HUD_STATE_QUEUING] = HUD_STYLES[HUD_STATE_PROCESSING]
HUD_STYLES[HUD_STATE_PREPARING] = HUD_STYLES[HUD_STATE_PROCESSING]


def hud_frame_near_rect(anchor_rect, screen_rect, *, size=(HUD_WIDTH, HUD_HEIGHT), gap=HUD_GAP):
    ax, ay, aw, ah = [float(value) for value in anchor_rect]
    sx, sy, sw, sh = [float(value) for value in screen_rect]
    width, height = [float(value) for value in size]
    width = min(width, max(1.0, sw - 2.0 * gap))
    height = min(height, max(1.0, sh - 2.0 * gap))
    x = min(max(ax, sx + gap), sx + sw - width - gap)
    y_above = ay + ah + gap
    y_below = ay - height - gap
    if y_above + height <= sy + sh - gap:
        y = y_above
    else:
        y = max(sy + gap, y_below)
    return (x, y, width, height)


def hud_recording_timer_label(elapsed_seconds):
    try:
        total_seconds = int(max(0.0, float(elapsed_seconds)))
    except (TypeError, ValueError):
        total_seconds = 0
    minutes, seconds = divmod(total_seconds, 60)
    return f"{minutes}:{seconds:02d}"


def hud_timer_label_for_state(state, *, recording_elapsed_seconds=None):
    if state != HUD_STATE_LISTENING or recording_elapsed_seconds is None:
        return ""
    return f"| {hud_recording_timer_label(recording_elapsed_seconds)}"


def hud_label_for_state(
    state,
    *,
    language_mode=DICTATION_LANGUAGE_ENGLISH,
    recording_elapsed_seconds=None,
):
    if state == HUD_STATE_LISTENING:
        return f"{HUD_LABELS[HUD_STATE_LISTENING]} {dictation_language_flag(language_mode)}"
    return HUD_LABELS.get(state, HUD_LABELS[HUD_STATE_PROCESSING])


def _estimated_label_width(text):
    width = 0.0
    text = str(text or "")
    index = 0
    while index < len(text):
        char = text[index]
        codepoint = ord(char)
        if codepoint in (0x200D, 0xFE0E, 0xFE0F):
            index += 1
            continue
        if 0x1F1E6 <= codepoint <= 0x1F1FF:
            width += 18.0
            if index + 1 < len(text) and 0x1F1E6 <= ord(text[index + 1]) <= 0x1F1FF:
                index += 2
            else:
                index += 1
            continue
        if char.isspace():
            width += 4.0
        elif char == ".":
            width += 3.2
        elif char == ":":
            width += 3.4
        elif char == "|":
            width += 4.4
        elif char.isdigit():
            width += 6.4
        elif ord(char) > 127:
            width += 18.0
        elif char in "ijlrtfI":
            width += 4.4
        elif char.isupper():
            width += 7.4
        else:
            width += 6.8
        index += 1
    return width


def hud_text_width(text, *, measured_width=None):
    if not text:
        return 0.0
    try:
        width = float(measured_width)
    except (TypeError, ValueError):
        width = _estimated_label_width(text)
    return max(1.0, float(math.ceil(width + 1.0)))


def hud_timer_label_width(timer_text, *, measured_width=None):
    if not timer_text:
        return 0.0
    return max(HUD_TIMER_LABEL_MIN_WIDTH, hud_text_width(timer_text, measured_width=measured_width))


def hud_size_for_state(
    state,
    *,
    language_mode=DICTATION_LANGUAGE_ENGLISH,
    recording_elapsed_seconds=None,
    label_text_width=None,
    timer_text_width=None,
    error_detail_height=None,
):
    if state == HUD_STATE_ERROR:
        height = HUD_ERROR_HEIGHT
        if error_detail_height is not None:
            height = math.ceil(40.0 + max(1.0, float(error_detail_height)))
        return (HUD_ERROR_WIDTH, float(height))
    label_text = hud_label_for_state(
        state,
        language_mode=language_mode,
        recording_elapsed_seconds=recording_elapsed_seconds,
    )
    timer_text = hud_timer_label_for_state(
        state,
        recording_elapsed_seconds=recording_elapsed_seconds,
    )
    label_width = hud_text_width(label_text, measured_width=label_text_width)
    timer_width = hud_timer_label_width(timer_text, measured_width=timer_text_width)
    content_width = label_width
    if timer_width > 0.0:
        content_width += HUD_TIMER_LABEL_GAP + timer_width
    width = content_width + HUD_HORIZONTAL_PADDING + HUD_TRAILING_PADDING
    max_width = (
        HUD_LISTENING_TIMER_WIDTH
        if state == HUD_STATE_LISTENING and recording_elapsed_seconds is not None
        else HUD_WIDTH
    )
    width = max(HUD_MIN_WIDTH, min(max_width, width))
    width = math.ceil(width / 2.0) * 2.0
    return (float(width), HUD_HEIGHT)


def hud_label_frame(
    *,
    width=HUD_WIDTH,
    height=HUD_HEIGHT,
    horizontal_padding=HUD_HORIZONTAL_PADDING,
    trailing_padding=HUD_TRAILING_PADDING,
    timer_visible=False,
    timer_width=HUD_TIMER_LABEL_MIN_WIDTH,
    error=False,
):
    label_height = min(float(height) - 4.0, 20.0)
    y = max(0.0, (float(height) - label_height) / 2.0 - 2.0)
    if error:
        y = max(0.0, float(height) - label_height - 8.0)
    available_width = max(
        1.0,
        float(width) - float(horizontal_padding) - float(trailing_padding),
    )
    if timer_visible:
        available_width = max(
            1.0,
            available_width - float(timer_width) - HUD_TIMER_LABEL_GAP,
        )
    return (
        float(horizontal_padding),
        y,
        available_width,
        label_height,
    )


def hud_error_detail_frame(width=HUD_ERROR_WIDTH, height=HUD_ERROR_HEIGHT):
    return (HUD_HORIZONTAL_PADDING, 8.0,
            max(1.0, width - HUD_HORIZONTAL_PADDING - HUD_TRAILING_PADDING), max(1.0, height - 40.0))


def hud_wrapped_error_text(value, *, max_width, max_lines, measure=None):
    """Fit bounded, word-wrapped error text using the actual display font."""
    measure = measure or _estimated_label_width
    remaining = " ".join(str(value or "").split())
    lines = []
    while remaining and len(lines) < max_lines:
        end = 0
        while end < len(remaining) and measure(remaining[:end + 1]) <= max_width:
            end += 1
        if end == len(remaining):
            lines.append(remaining)
            remaining = ""
            break
        split = remaining.rfind(" ", 0, end + 1)
        end = split if split > 0 else max(1, end)
        lines.append(remaining[:end].rstrip())
        remaining = remaining[end:].lstrip()
    if remaining and lines:
        last = lines[-1]
        while last and measure(last + "...") > max_width:
            last = last[:-1]
        lines[-1] = last.rstrip() + "..."
    return "\n".join(lines)


def hud_timer_label_frame(
    *,
    width=HUD_WIDTH,
    height=HUD_HEIGHT,
    horizontal_padding=HUD_HORIZONTAL_PADDING,
    trailing_padding=HUD_TRAILING_PADDING,
    timer_width=HUD_TIMER_LABEL_MIN_WIDTH,
):
    label_height = min(float(height) - 4.0, 20.0)
    y = max(0.0, (float(height) - label_height) / 2.0 - 2.0)
    timer_width = max(1.0, float(timer_width))
    x = max(float(horizontal_padding), float(width) - float(trailing_padding) - timer_width)
    return (x, y, timer_width, label_height)


def _measured_text_width(text, font, ns_string, ns_font_attribute_name):
    if not text:
        return 0.0
    try:
        size = ns_string.stringWithString_(str(text)).sizeWithAttributes_(
            {ns_font_attribute_name: font}
        )
        return float(size.width)
    except Exception:
        return None


def hud_style_for_state(state):
    return dict(HUD_STYLES.get(state, HUD_STYLES[HUD_STATE_PROCESSING]))


def hud_background_progress_visible_for_state(state):
    return state == HUD_STATE_PROCESSING


def hud_background_progress_colors_for_state(state, *, pulse_fraction=0.0):
    if not hud_background_progress_visible_for_state(state):
        return None
    pulse_fraction = max(0.0, min(1.0, float(pulse_fraction)))
    style = hud_style_for_state(state)
    return (
        _interpolate_tuple(
            style["background_pulse"],
            style["background_progress_base"],
            pulse_fraction,
        ),
        _interpolate_tuple(
            style["background"],
            style["background_progress_fill"],
            pulse_fraction,
        ),
    )


def hud_estimated_processing_seconds(audio_duration_seconds):
    try:
        duration = max(0.0, float(audio_duration_seconds))
    except (TypeError, ValueError):
        duration = 0.0

    tiny_audio = min(duration, 3.0)
    short_tail = min(max(0.0, duration - 3.0), 7.0)
    medium_tail = min(max(0.0, duration - 10.0), 10.0)
    longish_tail = min(max(0.0, duration - 20.0), 20.0)
    long_window_tail = min(max(0.0, duration - 40.0), 25.0)
    extra_long_tail = min(max(0.0, duration - 65.0), 35.0)
    very_long_tail = max(0.0, duration - 100.0)
    estimate = (
        3.0
        + tiny_audio * 0.25
        + short_tail * 0.18
        + medium_tail * 0.21
        + longish_tail * 0.16
        + long_window_tail * 0.35
        + extra_long_tail * 0.35
        + very_long_tail * 0.20
    )
    return max(
        HUD_PROCESSING_MIN_EXPECTED_SECONDS,
        min(HUD_PROCESSING_MAX_EXPECTED_SECONDS, estimate),
    )


def hud_clamped_processing_seconds(expected_seconds):
    try:
        expected = float(expected_seconds)
    except (TypeError, ValueError):
        expected = HUD_PROCESSING_DEFAULT_EXPECTED_SECONDS
    return max(
        HUD_PROCESSING_MIN_EXPECTED_SECONDS,
        min(HUD_PROCESSING_MAX_EXPECTED_SECONDS, expected),
    )


def hud_updated_processing_estimate_scale(
    current_scale,
    base_expected_seconds,
    actual_processing_seconds,
    *,
    smoothing=HUD_PROCESSING_ESTIMATE_SCALE_SMOOTHING,
):
    try:
        current = float(current_scale)
    except (TypeError, ValueError):
        current = 1.0
    current = max(
        HUD_PROCESSING_ESTIMATE_SCALE_MIN,
        min(HUD_PROCESSING_ESTIMATE_SCALE_MAX, current),
    )
    try:
        base_expected = float(base_expected_seconds)
        actual_processing = float(actual_processing_seconds)
    except (TypeError, ValueError):
        return current
    if base_expected <= 0.0 or actual_processing <= 0.0:
        return current
    observed_scale = max(
        HUD_PROCESSING_ESTIMATE_SCALE_MIN,
        min(HUD_PROCESSING_ESTIMATE_SCALE_MAX, actual_processing / base_expected),
    )
    smoothing = max(0.0, min(1.0, float(smoothing)))
    return max(
        HUD_PROCESSING_ESTIMATE_SCALE_MIN,
        min(
            HUD_PROCESSING_ESTIMATE_SCALE_MAX,
            current + (observed_scale - current) * smoothing,
        ),
    )


def hud_background_progress_fraction(
    elapsed_seconds,
    expected_seconds=HUD_PROCESSING_DEFAULT_EXPECTED_SECONDS,
    *,
    cap=HUD_BACKGROUND_PROGRESS_CAP,
):
    try:
        elapsed = max(0.0, float(elapsed_seconds))
    except (TypeError, ValueError):
        elapsed = 0.0
    try:
        expected = max(0.1, float(expected_seconds))
    except (TypeError, ValueError):
        expected = HUD_PROCESSING_DEFAULT_EXPECTED_SECONDS
    cap = max(0.0, min(1.0, float(cap)))
    return min(cap, (elapsed / expected) * cap)


def hud_background_fill_frame(width, height, fraction=0.0, *, inset=HUD_BACKGROUND_FILL_INSET):
    fraction = max(0.0, min(1.0, float(fraction)))
    inset = max(0.0, min(float(width) / 2.0, float(inset)))
    fill_width = max(0.0, (float(width) - inset * 2.0) * fraction)
    return (
        inset,
        inset,
        fill_width,
        max(0.0, float(height) - inset * 2.0),
    )


def _interpolate_tuple(start, end, fraction):
    fraction = max(0.0, min(1.0, float(fraction)))
    return tuple(float(a) + (float(b) - float(a)) * fraction for a, b in zip(start, end))


def hud_pulse_fraction(step, *, total_steps=HUD_PULSE_STEPS):
    total_steps = max(1, int(total_steps))
    position = int(step) % total_steps
    return 0.5 - 0.5 * math.cos((2.0 * math.pi * position) / total_steps)


def hud_resolved_style_for_state(state, *, pulse=False, pulse_fraction=None):
    style = hud_style_for_state(state)
    if pulse_fraction is None:
        pulse_fraction = 1.0 if pulse else 0.0
    pulse_fraction = max(0.0, min(1.0, float(pulse_fraction)))
    return {
        "background": _interpolate_tuple(
            style["background"],
            style["background_pulse"],
            pulse_fraction,
        ),
        "border": _interpolate_tuple(
            style["border"],
            style["border_pulse"],
            pulse_fraction,
        ),
        "border_width": 1.4 + (2.8 - 1.4) * pulse_fraction,
    }


def _screen_rect_for_point(point, ns_screen, ns_make_rect):
    screens = list(ns_screen.screens() or [])
    for screen in screens:
        frame = screen.frame()
        if (
            float(frame.origin.x) <= float(point.x) <= float(frame.origin.x + frame.size.width)
            and float(frame.origin.y) <= float(point.y) <= float(frame.origin.y + frame.size.height)
        ):
            return (
                float(frame.origin.x),
                float(frame.origin.y),
                float(frame.size.width),
                float(frame.size.height),
            )
    screen = ns_screen.mainScreen()
    frame = screen.frame() if screen else ns_make_rect(0, 0, 800, 600)
    return (
        float(frame.origin.x),
        float(frame.origin.y),
        float(frame.size.width),
        float(frame.size.height),
    )


class DictationFeedback:
    def __init__(self, *, log=None):
        self._log = log
        self._panel = None
        self._label = None
        self._timer_label = None
        self._detail_label = None
        self._generation = 0
        self._lock = threading.Lock()
        self._pulse_timer = None
        self._auto_hide_timer = None
        self._pulse_step = 0
        self._background_fill = None
        self._processing_started_at = None
        self._processing_expected_seconds = HUD_PROCESSING_DEFAULT_EXPECTED_SECONDS
        self._listening_started_at = None
        self._listening_language_mode = DICTATION_LANGUAGE_ENGLISH
        self._second_attempt_generation = None
        self._second_attempt_shown_at = None
        self._second_attempt_transition = None
        self._second_attempt_timer = None

    def show_listening(self, language_mode=DICTATION_LANGUAGE_ENGLISH):
        self._request_state(HUD_STATE_LISTENING, language_mode=language_mode)

    def show_processing(self, *, expected_seconds=None, animated=True, auto_hide_seconds=None,
                        second_attempt=False):
        self._request_state(
            HUD_STATE_SECOND_ATTEMPT if second_attempt else HUD_STATE_PROCESSING,
            processing_expected_seconds=None if second_attempt else expected_seconds,
            animated=animated and not second_attempt,
            auto_hide_seconds=auto_hide_seconds,
        )

    def show_queuing(self):
        self._request_state(HUD_STATE_QUEUING, animated=False)

    def show_preparing(self):
        self._request_state(HUD_STATE_PREPARING, animated=False)

    def show_restarting(self):
        self._request_state(HUD_STATE_RESTARTING)

    def show_loading(self):
        self._request_state(HUD_STATE_LOADING)

    def show_error(self, title="Dictation failed", detail="Details are in Last Issue in the menu."):
        self._request_state(HUD_STATE_ERROR, error_title=title, error_detail=detail)

    def show_no_speech(self):
        self._request_state(HUD_STATE_NO_SPEECH, animated=False, auto_hide_seconds=HUD_INFO_SECONDS)

    def show_unrecognized(self, *, auto_hide_seconds=HUD_INFO_SECONDS):
        self._request_state(
            HUD_STATE_UNRECOGNIZED, animated=False, auto_hide_seconds=auto_hide_seconds,
            respect_second_attempt_minimum=True,
        )

    def hide_processing(self, *, complete=False, wait=False, timeout=HUD_HIDE_WAIT_SECONDS,
                        respect_second_attempt_minimum=False):
        return self._request_state(
            None, complete=complete, wait=wait, timeout=timeout,
            respect_second_attempt_minimum=respect_second_attempt_minimum,
        )

    def _request_state(
        self,
        state,
        *,
        language_mode=DICTATION_LANGUAGE_ENGLISH,
        processing_expected_seconds=None,
        animated=True,
        auto_hide_seconds=None,
        error_title=None,
        error_detail=None,
        complete=False,
        wait=False,
        timeout=HUD_HIDE_WAIT_SECONDS,
        respect_second_attempt_minimum=False,
        expected_generation=None,
    ):
        transition = (
            state,
            dict(
                language_mode=language_mode,
                processing_expected_seconds=processing_expected_seconds,
                animated=animated,
                auto_hide_seconds=auto_hide_seconds,
                error_title=error_title,
                error_detail=error_detail,
                complete=complete,
                wait=wait,
                timeout=timeout,
            ),
        )
        deferred_generation = None
        old_timer = None
        with self._lock:
            if expected_generation is not None and expected_generation != self._generation:
                return False
            if (
                respect_second_attempt_minimum and not wait
                and self._second_attempt_generation == self._generation
            ):
                self._second_attempt_transition = transition
                deferred_generation = self._generation
            else:
                self._generation += 1
                generation = self._generation
                old_timer = self._second_attempt_timer
                self._second_attempt_timer = None
                self._second_attempt_generation = (
                    generation if state == HUD_STATE_SECOND_ATTEMPT else None
                )
                self._second_attempt_shown_at = None
                self._second_attempt_transition = None

        if deferred_generation is not None:
            self._schedule_second_attempt_transition(deferred_generation)
            return True
        if old_timer is not None:
            old_timer.cancel()

        request_started_at = time.perf_counter()

        def apply_state():
            self._apply_state(
                state,
                generation,
                language_mode,
                processing_expected_seconds=processing_expected_seconds,
                animated=animated,
                auto_hide_seconds=auto_hide_seconds,
                error_title=error_title,
                error_detail=error_detail,
                complete=complete,
                request_started_at=request_started_at,
            )

        if not wait:
            on_main_thread(apply_state)
            return True

        completed = threading.Event()

        def apply_state_and_signal():
            try:
                apply_state()
            finally:
                completed.set()

        on_main_thread(apply_state_and_signal)
        return completed.wait(max(0.0, float(timeout)))

    def _schedule_second_attempt_transition(self, generation):
        with self._lock:
            if (
                generation != self._generation
                or self._second_attempt_generation != generation
                or self._second_attempt_shown_at is None
                or self._second_attempt_transition is None
                or self._second_attempt_timer is not None
            ):
                return
            delay = max(
                0.0,
                HUD_SECOND_ATTEMPT_MIN_VISIBLE_SECONDS
                - (time.monotonic() - self._second_attempt_shown_at),
            )
            timer = threading.Timer(
                delay,
                lambda: on_main_thread(lambda: self._apply_second_attempt_transition(generation)),
            )
            timer.daemon = True
            self._second_attempt_timer = timer
        timer.start()

    def _apply_second_attempt_transition(self, generation):
        with self._lock:
            if generation != self._generation or self._second_attempt_generation != generation:
                return
            transition = self._second_attempt_transition
        if transition is not None:
            state, options = transition
            self._request_state(state, expected_generation=generation, **options)

    def _second_attempt_displayed(self, generation):
        with self._lock:
            if generation != self._generation or self._second_attempt_generation != generation:
                return
            self._second_attempt_shown_at = time.monotonic()
        self._schedule_second_attempt_transition(generation)

    def _second_attempt_unavailable(self, generation):
        with self._lock:
            if generation != self._generation or self._second_attempt_generation != generation:
                return
            self._second_attempt_generation = None
            transition = self._second_attempt_transition
        if transition is not None:
            state, options = transition
            self._request_state(state, expected_generation=generation, **options)

    def _generation_is_current(self, generation):
        with self._lock:
            return generation == self._generation

    def _apply_state(
        self,
        state,
        generation,
        language_mode=DICTATION_LANGUAGE_ENGLISH,
        *,
        processing_expected_seconds=None,
        animated=True,
        auto_hide_seconds=None,
        error_title=None,
        error_detail=None,
        complete=False,
        request_started_at=None,
    ):
        if not self._generation_is_current(generation):
            return
        if state is None:
            if complete:
                self._complete_and_hide_hud(generation)
            else:
                self._hide_hud()
            return
        shown = self._show_hud(
            state,
            language_mode=language_mode,
            processing_expected_seconds=processing_expected_seconds,
            animated=animated,
            auto_hide_seconds=auto_hide_seconds,
            error_title=error_title,
            error_detail=error_detail,
            request_started_at=request_started_at,
        )
        if state == HUD_STATE_SECOND_ATTEMPT:
            if shown:
                self._second_attempt_displayed(generation)
            else:
                self._second_attempt_unavailable(generation)

    def _show_hud(
        self,
        state,
        *,
        language_mode=DICTATION_LANGUAGE_ENGLISH,
        processing_expected_seconds=None,
        animated=True,
        auto_hide_seconds=None,
        error_title=None,
        error_detail=None,
        request_started_at=None,
    ):
        try:
            from AppKit import (
                NSBackingStoreBuffered,
                NSColor,
                NSEvent,
                NSFont,
                NSFontAttributeName,
                NSMakeRect,
                NSPanel,
                NSScreen,
                NSTextField,
                NSView,
                NSWindowCollectionBehaviorCanJoinAllSpaces,
                NSWindowCollectionBehaviorFullScreenAuxiliary,
                NSWindowStyleMaskBorderless,
                NSWindowStyleMaskNonactivatingPanel,
                NSStatusWindowLevel,
            )
            from Foundation import NSString

            self._prepare_listening_timer(state, language_mode)
            self._prepare_processing_progress(state, processing_expected_seconds)
            recording_elapsed_seconds = self._current_recording_elapsed_seconds(state)
            text = hud_label_for_state(
                state,
                language_mode=language_mode,
                recording_elapsed_seconds=recording_elapsed_seconds,
            )
            timer_text = hud_timer_label_for_state(
                state,
                recording_elapsed_seconds=recording_elapsed_seconds,
            )
            timer_visible = bool(timer_text)
            label_font = NSFont.boldSystemFontOfSize_(12.0)
            try:
                timer_font = NSFont.systemFontOfSize_weight_(12.0, -0.35)
            except Exception:
                timer_font = NSFont.systemFontOfSize_(12.0)
            label_text_width = _measured_text_width(
                text,
                label_font,
                NSString,
                NSFontAttributeName,
            )
            timer_text_width = _measured_text_width(
                timer_text,
                timer_font,
                NSString,
                NSFontAttributeName,
            )
            timer_label_width = hud_timer_label_width(
                timer_text,
                measured_width=timer_text_width,
            )
            width, height = hud_size_for_state(
                state,
                language_mode=language_mode,
                recording_elapsed_seconds=recording_elapsed_seconds,
                label_text_width=label_text_width,
                timer_text_width=timer_text_width,
            )
            point = NSEvent.mouseLocation()
            screen_rect = _screen_rect_for_point(point, NSScreen, NSMakeRect)
            width = min(width, max(1.0, screen_rect[2] - 2.0 * HUD_GAP))
            error = state == HUD_STATE_ERROR
            if error:
                available_width = width - HUD_HORIZONTAL_PADDING - HUD_TRAILING_PADDING
                text = hud_wrapped_error_text(
                    error_title or text, max_width=available_width, max_lines=1,
                    measure=lambda value: _measured_text_width(value, label_font, NSString, NSFontAttributeName),
                )
                detail_font = NSFont.systemFontOfSize_(12.0)
                if self._detail_label is None:
                    detail_label = NSTextField.alloc().initWithFrame_(NSMakeRect(*hud_error_detail_frame(width, height)))
                    detail_label.setBezeled_(False)
                    detail_label.setDrawsBackground_(False)
                    detail_label.setEditable_(False)
                    detail_label.setSelectable_(False)
                    detail_label.setFont_(detail_font)
                    detail_label.setTextColor_(NSColor.whiteColor().colorWithAlphaComponent_(0.96))
                    detail_label.cell().setUsesSingleLineMode_(False)
                    detail_label.cell().setWraps_(True)
                    detail_label.cell().setScrollable_(False)
                    self._detail_label = detail_label
                detail_bounds = NSMakeRect(0, 0, available_width, HUD_ERROR_HEIGHT)
                detail_cell = self._detail_label.cell()
                text_width = detail_cell.titleRectForBounds_(detail_bounds).size.width
                error_detail = hud_wrapped_error_text(
                    error_detail, max_width=max(1.0, text_width), max_lines=3,
                    measure=lambda value: _measured_text_width(value, detail_font, NSString, NSFontAttributeName),
                )
                self._detail_label.setStringValue_(error_detail or "")
                _, height = hud_size_for_state(
                    state, error_detail_height=detail_cell.cellSizeForBounds_(detail_bounds).height,
                )
            frame = hud_frame_near_rect(
                (float(point.x), float(point.y), 1.0, 1.0),
                screen_rect,
                size=(width, height),
            )
            if self._panel is None:
                style = NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel
                self._panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
                    NSMakeRect(*frame),
                    style,
                    NSBackingStoreBuffered,
                    False,
                )
                self._panel.setReleasedWhenClosed_(False)
                self._panel.setLevel_(NSStatusWindowLevel)
                self._panel.setOpaque_(False)
                self._panel.setBackgroundColor_(NSColor.clearColor())
                self._panel.setIgnoresMouseEvents_(True)
                self._panel.setCollectionBehavior_(
                    NSWindowCollectionBehaviorCanJoinAllSpaces
                    | NSWindowCollectionBehaviorFullScreenAuxiliary
                )
                content = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, width, height))
                content.setWantsLayer_(True)
                layer = content.layer()
                if layer is not None:
                    layer.setCornerRadius_(8.0)
                    layer.setMasksToBounds_(True)
                    layer.setBorderWidth_(1.4)
                    self._apply_hud_style(layer, NSColor, state)
                if animated:
                    self._ensure_background_fill_view(content, NSView, NSMakeRect)
                    self._apply_background_progress(
                        NSColor,
                        NSMakeRect,
                        state,
                        width=width,
                        height=height,
                        pulse_fraction=0.0,
                        progress_fraction=0.0,
                    )
                elif self._background_fill is not None:
                    self._background_fill.setHidden_(True)
                label = NSTextField.alloc().initWithFrame_(
                    NSMakeRect(
                        *hud_label_frame(
                            width=width,
                            height=height,
                            timer_visible=timer_visible,
                            timer_width=timer_label_width,
                            error=error,
                        )
                    )
                )
                label.setStringValue_(text)
                label.setBezeled_(False)
                label.setDrawsBackground_(False)
                label.setEditable_(False)
                label.setSelectable_(False)
                label.setFont_(label_font)
                label.setTextColor_(NSColor.whiteColor().colorWithAlphaComponent_(0.96))
                cell = label.cell()
                if cell is not None:
                    cell.setUsesSingleLineMode_(True)
                    cell.setWraps_(False)
                    cell.setScrollable_(True)
                content.addSubview_(label)
                timer_label = NSTextField.alloc().initWithFrame_(
                    NSMakeRect(
                        *hud_timer_label_frame(
                            width=width,
                            height=height,
                            timer_width=timer_label_width,
                        )
                    )
                )
                timer_label.setStringValue_(timer_text)
                timer_label.setBezeled_(False)
                timer_label.setDrawsBackground_(False)
                timer_label.setEditable_(False)
                timer_label.setSelectable_(False)
                timer_label.setFont_(timer_font)
                timer_label.setTextColor_(NSColor.whiteColor().colorWithAlphaComponent_(0.78))
                timer_cell = timer_label.cell()
                if timer_cell is not None:
                    timer_cell.setUsesSingleLineMode_(True)
                    timer_cell.setWraps_(False)
                    timer_cell.setScrollable_(True)
                timer_label.setHidden_(not timer_visible)
                content.addSubview_(timer_label)
                self._panel.setContentView_(content)
                self._label = label
                self._timer_label = timer_label
            elif self._panel.contentView() is not None:
                content = self._panel.contentView()
                content.setFrame_(NSMakeRect(0, 0, width, height))
                if content.layer() is not None:
                    self._apply_hud_style(content.layer(), NSColor, state)
                if animated:
                    self._ensure_background_fill_view(content, NSView, NSMakeRect)
                    self._apply_background_progress(
                        NSColor,
                        NSMakeRect,
                        state,
                        width=width,
                        height=height,
                        pulse_fraction=0.0,
                        progress_fraction=0.0,
                    )
                elif self._background_fill is not None:
                    self._background_fill.setHidden_(True)
            if self._label is not None:
                self._label.setFrame_(
                    NSMakeRect(
                        *hud_label_frame(
                            width=width,
                            height=height,
                            timer_visible=timer_visible,
                            timer_width=timer_label_width,
                            error=error,
                        )
                    )
                )
                self._label.setStringValue_(text)
            if self._detail_label is not None:
                self._detail_label.setHidden_(not error)
                if error:
                    if self._detail_label.superview() is None:
                        self._panel.contentView().addSubview_(self._detail_label)
                    self._detail_label.setFrame_(NSMakeRect(*hud_error_detail_frame(width, height)))
                    self._detail_label.setStringValue_(error_detail or "")
            if self._timer_label is not None:
                self._timer_label.setFrame_(
                    NSMakeRect(
                        *hud_timer_label_frame(
                            width=width,
                            height=height,
                            timer_width=timer_label_width,
                        )
                    )
                )
                self._timer_label.setStringValue_(timer_text)
                self._timer_label.setHidden_(not timer_visible)
            self._panel.setFrame_display_(NSMakeRect(*frame), True)
            self._panel.orderFrontRegardless()
            if request_started_at is not None:
                self._note(
                    "[dictation] hud shown "
                    f"state={state} elapsed_ms={(time.perf_counter() - request_started_at) * 1000.0:.1f}"
                )
            if animated:
                self._start_pulse(state)
            else:
                self._cancel_pulse_timer()
            self._cancel_auto_hide_timer()
            if auto_hide_seconds is not None:
                self._schedule_auto_hide(auto_hide_seconds)
            return True
        except Exception as exc:
            self._note(f"[dictation] hud feedback unavailable: {exc}")
            return False

    def _apply_hud_style(self, layer, ns_color, state, *, pulse_fraction=0.0):
        style = hud_resolved_style_for_state(state, pulse_fraction=pulse_fraction)
        progress_colors = hud_background_progress_colors_for_state(
            state,
            pulse_fraction=pulse_fraction,
        )
        bg = style["background"]
        border = style["border"]
        if progress_colors is not None:
            bg = progress_colors[0]
        layer.setBackgroundColor_(
            ns_color.colorWithCalibratedRed_green_blue_alpha_(*bg).CGColor()
        )
        layer.setBorderColor_(
            ns_color.colorWithCalibratedRed_green_blue_alpha_(*border).CGColor()
        )
        layer.setBorderWidth_(style["border_width"])

    def _ensure_background_fill_view(self, content, ns_view, ns_make_rect):
        if self._background_fill is not None:
            return
        fill = ns_view.alloc().initWithFrame_(
            ns_make_rect(*hud_background_fill_frame(HUD_WIDTH, HUD_HEIGHT, 0.0))
        )
        fill.setWantsLayer_(True)
        if fill.layer() is not None:
            fill.layer().setCornerRadius_(8.0)
            fill.layer().setMasksToBounds_(True)
        fill.setHidden_(True)
        content.addSubview_(fill)
        self._background_fill = fill

    def _apply_background_progress(
        self,
        ns_color,
        ns_make_rect,
        state,
        *,
        width,
        height,
        pulse_fraction=0.0,
        progress_fraction=0.0,
    ):
        if self._background_fill is None:
            return
        progress_colors = hud_background_progress_colors_for_state(
            state,
            pulse_fraction=pulse_fraction,
        )
        if progress_colors is None:
            self._background_fill.setHidden_(True)
            return
        self._background_fill.setHidden_(False)
        self._background_fill.setFrame_(
            ns_make_rect(*hud_background_fill_frame(width, height, progress_fraction))
        )
        fill_layer = self._background_fill.layer()
        if fill_layer is None:
            return
        fill_layer.setBackgroundColor_(
            ns_color.colorWithCalibratedRed_green_blue_alpha_(*progress_colors[1]).CGColor()
        )
        fill_layer.setCornerRadius_(8.0)
        fill_layer.setMasksToBounds_(True)

    def _prepare_processing_progress(self, state, expected_seconds):
        if not hud_background_progress_visible_for_state(state):
            self._processing_started_at = None
            self._processing_expected_seconds = HUD_PROCESSING_DEFAULT_EXPECTED_SECONDS
            return
        self._processing_started_at = time.monotonic()
        if expected_seconds is None:
            self._processing_expected_seconds = HUD_PROCESSING_DEFAULT_EXPECTED_SECONDS
            return
        self._processing_expected_seconds = hud_clamped_processing_seconds(expected_seconds)

    def _prepare_listening_timer(self, state, language_mode):
        if state != HUD_STATE_LISTENING:
            self._listening_started_at = None
            self._listening_language_mode = DICTATION_LANGUAGE_ENGLISH
            return
        self._listening_started_at = time.monotonic()
        self._listening_language_mode = language_mode

    def _current_recording_elapsed_seconds(self, state):
        if state != HUD_STATE_LISTENING or self._listening_started_at is None:
            return None
        return time.monotonic() - self._listening_started_at

    def _update_listening_timer_label(self, state):
        if state != HUD_STATE_LISTENING or self._timer_label is None:
            return
        elapsed = self._current_recording_elapsed_seconds(state)
        if elapsed is None:
            return
        self._timer_label.setStringValue_(
            hud_timer_label_for_state(state, recording_elapsed_seconds=elapsed)
        )

    def _current_background_progress_fraction(self, state):
        if not hud_background_progress_visible_for_state(state) or self._processing_started_at is None:
            return 0.0
        return hud_background_progress_fraction(
            time.monotonic() - self._processing_started_at,
            self._processing_expected_seconds,
        )

    def _complete_and_hide_hud(self, generation):
        self._cancel_pulse_timer()
        if HUD_COMPLETION_HOLD_SECONDS <= 0.0:
            self._hide_hud_if_current(generation)
            return
        try:
            from AppKit import NSColor, NSMakeRect

            if self._panel is not None:
                content = self._panel.contentView()
                if content is not None and content.layer() is not None:
                    self._apply_hud_style(content.layer(), NSColor, HUD_STATE_PROCESSING)
                    frame = content.frame()
                    self._apply_background_progress(
                        NSColor,
                        NSMakeRect,
                        HUD_STATE_PROCESSING,
                        width=float(frame.size.width),
                        height=float(frame.size.height),
                        progress_fraction=1.0,
                    )
        except Exception as exc:
            self._note(f"[dictation] hud completion unavailable: {exc}")
            self._hide_hud()
            return
        timer = threading.Timer(
            HUD_COMPLETION_HOLD_SECONDS,
            lambda: on_main_thread(lambda: self._hide_hud_if_current(generation)),
        )
        timer.daemon = True
        timer.start()

    def _hide_hud_if_current(self, generation):
        if self._generation_is_current(generation):
            self._hide_hud()

    def _schedule_auto_hide(self, seconds):
        with self._lock:
            generation = self._generation
        timer = threading.Timer(
            max(0.0, float(seconds)),
            lambda: on_main_thread(lambda: self._hide_hud_if_current(generation)),
        )
        timer.daemon = True
        self._auto_hide_timer = timer
        timer.start()

    def _cancel_auto_hide_timer(self):
        timer = self._auto_hide_timer
        self._auto_hide_timer = None
        if timer is not None:
            timer.cancel()

    def _start_pulse(self, state):
        with self._lock:
            generation = self._generation
        self._cancel_pulse_timer()
        self._pulse_step = 0
        self._schedule_pulse(state, generation)

    def _schedule_pulse(self, state, generation):
        timer = threading.Timer(
            HUD_PULSE_INTERVAL_SECONDS,
            lambda: on_main_thread(lambda: self._apply_pulse_tick(state, generation)),
        )
        timer.daemon = True
        self._pulse_timer = timer
        timer.start()

    def _apply_pulse_tick(self, state, generation):
        if not self._generation_is_current(generation):
            return
        try:
            from AppKit import NSColor, NSMakeRect

            if self._panel is None:
                return
            content = self._panel.contentView()
            if content is None or content.layer() is None:
                return
            self._pulse_step += 1
            self._apply_hud_style(
                content.layer(),
                NSColor,
                state,
                pulse_fraction=hud_pulse_fraction(self._pulse_step),
            )
            frame = content.frame()
            pulse_fraction = hud_pulse_fraction(self._pulse_step)
            self._update_listening_timer_label(state)
            self._apply_background_progress(
                NSColor,
                NSMakeRect,
                state,
                width=float(frame.size.width),
                height=float(frame.size.height),
                pulse_fraction=pulse_fraction,
                progress_fraction=self._current_background_progress_fraction(state),
            )
            self._schedule_pulse(state, generation)
        except Exception as exc:
            self._note(f"[dictation] hud pulse unavailable: {exc}")

    def _cancel_pulse_timer(self):
        timer = self._pulse_timer
        self._pulse_timer = None
        if timer is not None:
            timer.cancel()

    def _hide_hud(self):
        self._cancel_pulse_timer()
        self._cancel_auto_hide_timer()
        self._processing_started_at = None
        self._processing_expected_seconds = HUD_PROCESSING_DEFAULT_EXPECTED_SECONDS
        self._listening_started_at = None
        self._listening_language_mode = DICTATION_LANGUAGE_ENGLISH
        if self._panel is None:
            return
        try:
            if self._background_fill is not None:
                self._background_fill.setHidden_(True)
            if self._timer_label is not None:
                self._timer_label.setHidden_(True)
            content = self._panel.contentView()
            if content is not None and content.layer() is not None:
                content.layer().removeAllAnimations()
            self._panel.orderOut_(None)
        except Exception as exc:
            self._note(f"[dictation] hud hide failed: {exc}")

    def _note(self, message):
        if self._log:
            self._log(message)
