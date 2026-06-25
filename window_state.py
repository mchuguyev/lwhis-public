DEFAULT_WINDOW_FRAME = [200.0, 200.0, 720.0, 520.0]
MIN_WINDOW_WIDTH = 360.0
MIN_WINDOW_HEIGHT = 240.0


def normalize_window_frame(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return DEFAULT_WINDOW_FRAME.copy()
    try:
        x, y, width, height = [float(item) for item in value]
    except (TypeError, ValueError):
        return DEFAULT_WINDOW_FRAME.copy()
    if width < MIN_WINDOW_WIDTH or height < MIN_WINDOW_HEIGHT:
        return DEFAULT_WINDOW_FRAME.copy()
    return [x, y, width, height]
