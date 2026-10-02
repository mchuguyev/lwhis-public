# Troubleshooting

## Error Feedback

A failed dictation briefly shows `Error: see menu` in the HUD, without opening
a dialog. `Settings > Last Issue` keeps a summary and a `Copy Issue Details`
action after the HUD disappears. Input-device fallback is recorded there without
interrupting recording. The next dictation can start immediately.

Short dictations still skip the processing HUD. Their text is pasted as soon as
it is ready; no completion animation or HUD delay is required before insertion.

## Text Does Not Paste

Grant Accessibility permission to LWhis Dictation:

1. Open System Settings.
2. Go to Privacy & Security.
3. Open Accessibility.
4. Enable LWhis Dictation.
5. Restart the app.

Use **Copy Last Dictation** to recover recognized text, even if the paste failed
or the app has since restarted. This action deliberately replaces clipboard
contents; failed automatic insertion does not do so as a recovery measure.
The menu item is disabled when there is no usable transcript.

## Microphone Does Not Record

Grant Microphone permission to LWhis Dictation in System Settings, then restart the app.

## App Says It Is Already Running

Only one Dictation instance should run at a time. Quit the existing menu-bar app, or find the process:

```bash
pgrep -af "LWhis Dictation|app_dictation|dictation_app"
```

## First Transcription Is Slow

The first run may download or warm the MLX Whisper model. Later runs should be faster.
If startup warmup fails temporarily, the next dictation retries through ASR
without requiring a restart or model switch. An explicitly configured
`HF_HUB_OFFLINE` value is preserved; missing models require network access.

## Audio Ducking Does Not Work

Some output devices do not expose system volume control. LWhis then tries Apple Music volume control if Music is available and permission is granted. Denying this permission should not break dictation; it only disables that fallback.

Volume commands time out after two seconds without blocking capture finalization.
If restoring volume fails, the original level remains saved for a later restore
attempt or the next app launch. A new recording does not replace that saved level
with the already-ducked volume.

Quit and Restart stop the capture worker and attempt to restore volume before
exiting. They also wait briefly for any pending Last Dictation save. If cleanup
or saving cannot finish, the app stays open and reports the problem under
`Settings > Last Issue`; retry once the operation has finished.

## ASR Server Looks Stale

The local server listens on `127.0.0.1:17654`. If behavior looks stale after code changes, quit the apps and stop stale server processes:

```bash
pgrep -af "asr_server"
```

Then restart the app.

## Debug A Bad Dictation

Enable `Settings > Include Debug Details`, reproduce the issue, then choose
`Settings > Reveal Last Dictation`. The single archive is stored at:

```text
~/Library/Application Support/LWhis Dictation/Last Dictation/last_dictation.zip
```

The archive contains `audio.wav` and `metadata.json`. Debug metadata includes
model, decode mode, ASR route, audio levels, detected language, and transcript
text. The next processed dictation replaces it, so inspect or copy it before
dictating again. There is no rolling audio history.
