from audio_capture import is_blackhole_device_name


def input_device_name(devices, index, default="Default"):
    if index is None:
        return default
    try:
        device = devices[index]
    except Exception:
        return default
    if device.get("max_input_channels", 0) <= 0:
        return default
    return device.get("name") or default


def normalize_input_index(devices, index):
    if index is None:
        return None
    try:
        device = devices[index]
    except Exception:
        return None
    if device.get("max_input_channels", 0) <= 0:
        return None
    return index


def default_dictation_input_index(devices, preferred_index=None):
    normalized = normalize_input_index(devices, preferred_index)
    if normalized is not None:
        name = input_device_name(devices, normalized, default="")
        if not is_blackhole_device_name(name):
            return normalized

    preferred_terms = ("microphone", "mic")
    for term in preferred_terms:
        for index, device in enumerate(devices):
            name = device.get("name", "")
            if (
                device.get("max_input_channels", 0) > 0
                and term in name.lower()
                and not is_blackhole_device_name(name)
            ):
                return index

    for index, device in enumerate(devices):
        name = device.get("name", "")
        if device.get("max_input_channels", 0) > 0 and not is_blackhole_device_name(name):
            return index

    return None


def default_live_input_index(devices, dictation_input_index=None):
    for index, device in enumerate(devices):
        if device.get("max_input_channels", 0) > 0 and is_blackhole_device_name(device.get("name", "")):
            return index
    return normalize_input_index(devices, dictation_input_index)


def live_microphone_input_index(
    devices,
    *,
    dictation_input_index=None,
    live_input_index=None,
    include_microphone=True,
):
    if not include_microphone:
        return None
    normalized = default_dictation_input_index(devices, dictation_input_index)
    if normalized is not None and normalized != live_input_index:
        return normalized
    return default_dictation_input_index(devices, None)


def live_capture_device_selection(
    devices,
    *,
    live_input_index=None,
    live_input_name="Default",
    dictation_input_index=None,
    include_microphone=True,
):
    microphone_input_index = live_microphone_input_index(
        devices,
        dictation_input_index=dictation_input_index,
        live_input_index=live_input_index,
        include_microphone=include_microphone,
    )
    return {
        "input_device_index": live_input_index,
        "input_device_name": live_input_name,
        "microphone_input_device_index": microphone_input_index,
        "microphone_input_device_name": input_device_name(
            devices,
            microphone_input_index,
            default="Default",
        ),
    }
