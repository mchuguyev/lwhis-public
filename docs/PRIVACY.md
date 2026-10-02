# Privacy

LWhis Dictation is designed for local use.

## Audio

Dictation audio is recorded from the selected microphone and sent to the local MLX Whisper backend. The app does not send audio to a cloud ASR provider.

## Permissions

The app may request:

- Microphone: required for dictation recording.
- Accessibility: required to paste text into the active app.
- Apple Events for Music: optional, used only when audio ducking falls back to Apple Music volume control.

## Local Storage

Settings, logs, locks, and audio-duck state live under:

```text
~/Library/Application Support/LWhis Dictation/
```

The app retains one latest processed dictation, with microphone audio and
recognized text, so the text can be copied after a restart. It is saved locally
in the background after the paste attempt:

```text
~/Library/Application Support/LWhis Dictation/Last Dictation/last_dictation.zip
```

The archive contains `audio.wav` and `metadata.json`. Each processed dictation
replaces it, even when recognition fails (in that case the new audio is retained
without a usable transcript). Cancelled and silent captures do not replace it.
The archive is readable and writable only by the current user; it is not
encrypted. Quit the app and delete the archive to remove the saved dictation.

`Settings > Include Debug Details` is off by default and adds ASR results, audio
metrics, decode options, and glossary terms to this same archive. It does not
create additional recordings. Debug archives from older versions under
`~/Library/Caches/LWhis Dictation/Debug Dictations/` are not imported or deleted
automatically. They can be removed manually if no longer needed.

Keep saved audio, transcripts, and diagnostic files local; do not commit them.

## Network

The app may use the network only when dependencies or model files are downloaded during setup or first model cache population. Normal dictation uses local model files.
