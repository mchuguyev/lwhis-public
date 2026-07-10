"""Best-effort visual feedback for ordinary dictation states."""

import math
import threading

from appkit_ui import on_main_thread
from dictation_language import DICTATION_LANGUAGE_ENGLISH, dictation_language_flag


HUD_WIDTH = 188.0
HUD_HEIGHT = 30.0
HUD_GAP = 8.0
HUD_MIN_WIDTH = 142.0
HUD_HORIZONTAL_PADDING = 12.0
HUD_PULSE_INTERVAL_SECONDS = 0.05
HUD_PULSE_STEPS = 32
HUD_STATE_LISTENING = "listening"
HUD_STATE_PROCESSING = "processing"
HUD_STATE_RESTARTING = "restarting"
HUD_STATE_LOADING = "loading"
HUD_LABELS = {
    HUD_STATE_LISTENING: "🎙 Listening...",
    HUD_STATE_PROCESSING: "✍️ Transcribing...",
    HUD_STATE_RESTARTING: "🎙 Restarting...",
    HUD_STATE_LOADING: "🎙 Loading...",
}
HUD_STYLES = {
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


def hud_frame_near_rect(anchor_rect, screen_rect, *, size=(HUD_WIDTH, HUD_HEIGHT), gap=HUD_GAP):
    ax, ay, aw, ah = [float(value) for value in anchor_rect]
    sx, sy, sw, sh = [float(value) for value in screen_rect]
    width, height = [float(value) for value in size]
    x = min(max(ax, sx + gap), sx + sw - width - gap)
    y_above = ay + ah + gap
    y_below = ay - height - gap
    if y_above + height <= sy + sh - gap:
        y = y_above
    else:
        y = max(sy + gap, y_below)
    return (x, y, width, height)


def hud_label_for_state(state, *, language_mode=DICTATION_LANGUAGE_ENGLISH):
    if state == HUD_STATE_LISTENING:
        return f"{HUD_LABELS[HUD_STATE_LISTENING]} {dictation_language_flag(language_mode)}"
    return HUD_LABELS.get(state, HUD_LABELS[HUD_STATE_PROCESSING])


def _estimated_label_width(text):
    width = 0.0
    for char in str(text or ""):
        if char.isspace():
            width += 4.0
        elif char == ".":
            width += 3.5
        elif ord(char) > 127:
            width += 18.0
        else:
            width += 7.4
    return width


def hud_size_for_state(state, *, language_mode=DICTATION_LANGUAGE_ENGLISH):
    label_width = _estimated_label_width(hud_label_for_state(state, language_mode=language_mode))
    width = label_width + HUD_HORIZONTAL_PADDING * 2.0
    width = max(HUD_MIN_WIDTH, min(HUD_WIDTH, width))
    width = math.ceil(width / 2.0) * 2.0
    return (float(width), HUD_HEIGHT)


def hud_label_frame(*, width=HUD_WIDTH, height=HUD_HEIGHT, horizontal_padding=HUD_HORIZONTAL_PADDING):
    label_height = min(float(height) - 4.0, 20.0)
    y = max(0.0, (float(height) - label_height) / 2.0 - 2.0)
    return (
        float(horizontal_padding),
        y,
        max(1.0, float(width) - float(horizontal_padding) * 2.0),
        label_height,
    )


def hud_style_for_state(state):
    return dict(HUD_STYLES.get(state, HUD_STYLES[HUD_STATE_PROCESSING]))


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
        self._generation = 0
        self._lock = threading.Lock()
        self._pulse_timer = None
        self._pulse_step = 0

    def show_listening(self, language_mode=DICTATION_LANGUAGE_ENGLISH):
        self._request_state(HUD_STATE_LISTENING, language_mode=language_mode)

    def show_processing(self):
        self._request_state(HUD_STATE_PROCESSING)

    def show_restarting(self):
        self._request_state(HUD_STATE_RESTARTING)

    def show_loading(self):
        self._request_state(HUD_STATE_LOADING)

    def hide_processing(self):
        self._request_state(None)

    def _request_state(self, state, *, language_mode=DICTATION_LANGUAGE_ENGLISH):
        with self._lock:
            self._generation += 1
            generation = self._generation
        on_main_thread(lambda: self._apply_state(state, generation, language_mode))

    def _generation_is_current(self, generation):
        with self._lock:
            return generation == self._generation

    def _apply_state(self, state, generation, language_mode=DICTATION_LANGUAGE_ENGLISH):
        if not self._generation_is_current(generation):
            return
        if state is None:
            self._hide_hud()
            return
        self._show_hud(state, language_mode=language_mode)

    def _show_hud(self, state, *, language_mode=DICTATION_LANGUAGE_ENGLISH):
        try:
            from AppKit import (
                NSBackingStoreBuffered,
                NSColor,
                NSEvent,
                NSFont,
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

            text = hud_label_for_state(state, language_mode=language_mode)
            width, height = hud_size_for_state(state, language_mode=language_mode)
            point = NSEvent.mouseLocation()
            frame = hud_frame_near_rect(
                (float(point.x), float(point.y), 1.0, 1.0),
                _screen_rect_for_point(point, NSScreen, NSMakeRect),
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
                    layer.setBorderWidth_(1.4)
                    self._apply_hud_style(layer, NSColor, state)
                label = NSTextField.alloc().initWithFrame_(
                    NSMakeRect(*hud_label_frame(width=width, height=height))
                )
                label.setStringValue_(text)
                label.setBezeled_(False)
                label.setDrawsBackground_(False)
                label.setEditable_(False)
                label.setSelectable_(False)
                label.setFont_(NSFont.boldSystemFontOfSize_(12.0))
                label.setTextColor_(NSColor.whiteColor().colorWithAlphaComponent_(0.96))
                cell = label.cell()
                if cell is not None:
                    cell.setUsesSingleLineMode_(True)
                    cell.setWraps_(False)
                    cell.setScrollable_(True)
                content.addSubview_(label)
                self._panel.setContentView_(content)
                self._label = label
            elif self._panel.contentView() is not None:
                content = self._panel.contentView()
                content.setFrame_(NSMakeRect(0, 0, width, height))
                if content.layer() is not None:
                    self._apply_hud_style(content.layer(), NSColor, state)
            if self._label is not None:
                self._label.setFrame_(NSMakeRect(*hud_label_frame(width=width, height=height)))
                self._label.setStringValue_(text)
            self._panel.setFrame_display_(NSMakeRect(*frame), True)
            self._panel.orderFrontRegardless()
            self._start_pulse(state)
        except Exception as exc:
            self._note(f"[dictation] hud feedback unavailable: {exc}")

    def _apply_hud_style(self, layer, ns_color, state, *, pulse_fraction=0.0):
        style = hud_resolved_style_for_state(state, pulse_fraction=pulse_fraction)
        bg = style["background"]
        border = style["border"]
        layer.setBackgroundColor_(
            ns_color.colorWithCalibratedRed_green_blue_alpha_(*bg).CGColor()
        )
        layer.setBorderColor_(
            ns_color.colorWithCalibratedRed_green_blue_alpha_(*border).CGColor()
        )
        layer.setBorderWidth_(style["border_width"])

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
            from AppKit import NSColor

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
        if self._panel is None:
            return
        try:
            content = self._panel.contentView()
            if content is not None and content.layer() is not None:
                content.layer().removeAllAnimations()
            self._panel.orderOut_(None)
        except Exception as exc:
            self._note(f"[dictation] hud hide failed: {exc}")

    def _note(self, message):
        if self._log:
            self._log(message)
