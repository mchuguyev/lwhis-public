# Troubleshooting

## Error Feedback

A technical failure shows its cause in the HUD for about three seconds, without opening
a dialog. `Last Issue` keeps a summary and a `Copy Issue Details`
action after the HUD disappears. Input-device fallback is recorded there without
interrupting recording. The next dictation can start immediately.

Silence detected before ASR shows a brief `No speech heard` status. If ASR runs
but produces no reliable text, the status is `Speech not recognized`; neither
outcome is a technical error or creates a Last Issue. Short dictations show a
static processing HUD briefly, but text is pasted as soon as it is ready.
Pressing Right Command while transcription is running cancels that result and
starts a new recording when the key is held. Escape cancels without a status.
Settings-save failures appear in Last Issue without interrupting a recording;
current choices remain active for this session.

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

An explicitly selected input is saved by name and host API, not only its current
PortAudio index. Capture resolves it again inside the audio worker. Missing inputs
or indistinguishable duplicate names fall back to the system default and record
`Microphone changed` in Last Issue. This logical identity is not a hardware UID;
rename or duplicate-name ambiguity requires selecting the input again. The Default
choice follows macOS and keeps the fast path free of extra device queries.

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

Use `Settings > Retry Last Dictation` to recognize the saved audio again, including
after an app restart. It uses the current model and the saved language mode, then
pastes into the currently focused field. Escape cancels the retry like a new
dictation. Invalid audio is reported without replacing the archive.
