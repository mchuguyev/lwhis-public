# Troubleshooting

## Text Does Not Paste

Grant Accessibility permission to LWhis Dictation:

1. Open System Settings.
2. Go to Privacy & Security.
3. Open Accessibility.
4. Enable LWhis Dictation.
5. Restart the app.

## Microphone Does Not Record

Grant Microphone permission to LWhis Dictation in System Settings, then restart the app.

## App Says It Is Already Running

Only one Dictation instance should run at a time. Quit the existing menu-bar app, or find the process:

```bash
pgrep -af "LWhis Dictation|app_dictation|dictation_app"
```

## First Transcription Is Slow

The first run may download or warm the MLX Whisper model. Later runs should be faster.

## Audio Ducking Does Not Work

Some output devices do not expose system volume control. LWhis then tries Apple Music volume control if Music is available and permission is granted. Denying this permission should not break dictation; it only disables that fallback.

## ASR Server Looks Stale

The local server listens on `127.0.0.1:17654`. If behavior looks stale after code changes, quit the apps and stop stale server processes:

```bash
pgrep -af "asr_server"
```

Then restart the app.

## Debug A Bad Dictation

Enable `Dictation > Save Debug Dictations`, reproduce the issue, then inspect the newest folder under:

```text
~/Library/Caches/LWhis Dictation/Debug Dictations/
```

The metadata includes model, decode mode, ASR route, audio levels, detected language, and transcript text.
