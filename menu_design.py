def summary_labels(*, dictation_input_name, live_input_name, model_key):
    return [
        f"🎙️ Dictation: {dictation_input_name}",
        f"🎧 Live Source: {live_input_name}",
        f"🧠 Model: {model_key}",
    ]


def menu_overview_labels(*, live_active, dictation_input_name, live_input_name, model_key, call_labels=()):
    del live_active
    return [
        "🆕 New Live Call",
        *list(call_labels),
        *summary_labels(
            dictation_input_name=dictation_input_name,
            live_input_name=live_input_name,
            model_key=model_key,
        ),
        "⚙️ Dictation",
        "📋 Copy Last Dictation",
        "📝 Live Transcript",
        "🧠 Model",
        "🔐 Accessibility Permission",
        "⏻ Quit",
    ]
