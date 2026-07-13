"""Clipboard-oriented UI helpers for Dictation."""

LAST_DICTATION_NOTIFICATION_MAX_CHARS = 500


def copied_dictation_notification_message(
    text,
    *,
    max_chars=LAST_DICTATION_NOTIFICATION_MAX_CHARS,
):
    clean = str(text or "").strip()
    if len(clean) <= max_chars:
        return f"Copied text:\n{clean}"
    preview = clean[:max_chars].rstrip()
    return f"Copied text:\n{preview}..."
