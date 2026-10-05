"""Persist a logical input identity instead of a transient PortAudio index."""


def input_identity(device):
    if not isinstance(device, dict) or device.get("max_input_channels", 0) <= 0:
        return None
    name = device.get("name")
    if not isinstance(name, str) or not name:
        return None
    return {"name": name, "hostapi": str(device.get("hostapi_name", device.get("hostapi", "")))}


def resolve_input_identity(devices, identity):
    if not isinstance(identity, dict):
        return None
    matches = [index for index, device in enumerate(devices) if input_identity(device) == identity]
    return matches[0] if len(matches) == 1 else None
