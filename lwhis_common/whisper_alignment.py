"""Reuse one decode window's encoder output for Whisper word alignment."""


def alignment_forward(model, mel, tokens, *, audio_features=None):
    """Return alignment logits/attention from unbatched window inputs."""
    if audio_features is None:
        return model.forward_with_cross_qk(mel[None, :], tokens[None, :])

    # DecodingResult holds one window, without the decoder's batch dimension.
    logits, _, cross_qk = model.decoder(tokens[None, :], audio_features[None, :])
    return logits, cross_qk
