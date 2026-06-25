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

Debug dictation captures are off by default. If explicitly enabled, they live under:

```text
~/Library/Caches/LWhis Dictation/Debug Dictations/
```

Debug captures may include microphone audio and transcripts. Keep them local and do not commit them.

## Network

The app may use the network only when dependencies or model files are downloaded during setup or first model cache population. Normal dictation uses local model files.
