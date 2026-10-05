"""Readable Dictation errors, with full diagnostic detail kept in the menu."""

import textwrap


def issue_hud_message(summary, detail):
    summary, detail = str(summary), str(detail)
    if summary == "No usable transcript":
        title = "No words recognized" if detail.startswith("The recognizer returned no words.") else "Speech not recognized"
        return title, "Nothing was pasted. Please repeat the phrase."
    if summary == "Paste failed":
        return "Text could not be pasted", "Use Copy Last Dictation in the menu, then paste into your field."
    if summary == "No speech detected":
        return summary, "Speak closer to the microphone or check Settings > Input."
    if summary == "Microphone unavailable":
        return summary, "Check Settings > Input and macOS Microphone permission."
    if summary == "Paste permission missing":
        return summary, "Enable Accessibility Permission in the menu, then restart Dictation."
    if summary == "Transcription failed":
        if detail == "ASR server HTTP 503" or detail.startswith("ASR server HTTP 503: ASR request queue is full"):
            return "ASR queue is full", "Wait a moment, then try dictating again."
        if detail.startswith("ASR server HTTP 504"):
            return "ASR wait timed out", "Try again when other transcription work has finished."
        if detail.startswith("ASR server unavailable:"):
            return "ASR server unavailable", "Try again or restart Dictation when idle."
        if detail.startswith("ASR server HTTP "):
            reason = detail.partition(": ")[2]
            return "ASR could not transcribe", reason or detail
    return summary, detail or "No additional details were provided."


def issue_menu_lines(detail, *, width=64, max_lines=8):
    lines = []
    for paragraph in str(detail).splitlines():
        lines.extend(textwrap.wrap(paragraph, width=width) or [""])
    if len(lines) > max_lines:
        return lines[:max_lines] + ["More details: use Copy Issue Details."]
    return lines or ["No additional details were provided."]


def unrecognized_dictation_detail(result, text, *, audio_duration, fallback_ran):
    raw_text = (result or {}).get("text", text)
    has_words = any(char.isalnum() for char in str(raw_text or ""))
    outcome = ("The recognizer returned text, but it failed the reliability checks."
               if has_words else "The recognizer returned no words.")
    language = str((result or {}).get("language") or "unknown")
    retry = "completed" if fallback_ran else "not run"
    return (f"{outcome} Nothing was pasted. Please repeat the phrase.\n"
            f"Audio: {audio_duration:.2f}s. Quality retry: {retry}. Detected language: {language}.")
