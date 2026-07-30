"""Single source of truth for available ASR models."""

DEFAULT_MODEL_KEY = "large-v3"
DEFAULT_LIVE_MODEL_KEY = "turbo"
DEFAULT_FINAL_MODEL_KEY = DEFAULT_MODEL_KEY

MODELS = {
    "turbo": "mlx-community/whisper-large-v3-turbo",
    "turbo-q4": "mlx-community/whisper-large-v3-turbo-q4",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "distil": "mlx-community/distil-whisper-large-v3",
    "medium": "mlx-community/whisper-medium-mlx",
}
