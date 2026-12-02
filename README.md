# LWhis Dictation

Local macOS menu-bar dictation for Apple Silicon.

Hold the right `Command` key, speak, release the key, and LWhis pastes the transcribed text into the active text field. Speech recognition runs locally with MLX Whisper. This repository also owns the local loopback ASR server used by the companion Live Transcriber repository.

Speed from speech to pasted text is the primary product priority. UI feedback,
diagnostics, and persistence must not add latency to recognition or insertion;
any unavoidable latency trade-off requires an explicit decision.

## What Is In This Repository

- Dictation menu-bar app: `app_dictation.py`, `dictation_app.py`
- Local ASR contract and server: `asr.py`, `asr_server.py`, `asr_client.py`
- Native macOS launcher source: `tools/lwhis_launcher.c`
- macOS app bundle build: `tools/build_macos_app.sh`
- Source app assets: `assets/appicon/`, `packaging/macos/`
- Tests: `tests/`

Live Transcriber work lives in the sibling repository `../lwhis-live`.

## Requirements

- macOS on Apple Silicon
- Native Python 3.12 (Homebrew recommended)
- Xcode Command Line Tools for `clang` and `codesign`
- Microphone permission
- Accessibility permission for paste automation

## Quickstart

Installing from a supplied source ZIP needs no GitHub account, Hugging Face
token, or paid API key.

1. Install the [prerequisites](docs/SETUP.md#prerequisites) once: Python 3.12 and Xcode Command Line Tools.
2. Get the source ZIP from the repository owner, or [download it with repository access](https://github.com/mchuguyev/lwhis-public/archive/refs/heads/main.zip). Extract it and move the folder to a permanent location, for example `~/Applications/lwhis-public-main`.
3. Double-click `Install.command` inside that folder. It installs dependencies, runs tests, builds the app, checks the source, and launches Dictation.

Alternatively, open Terminal in the extracted folder and run:

```bash
./scripts/setup_local_app.sh
```

The ZIP works directly: no `git init`, clone, or separate Git installation is
needed. For a Git workflow, clone `https://github.com/mchuguyev/lwhis-public.git`
with repository access and run the same script. The `lwhis-public` name does not
guarantee anonymous access: a private repository returns 404 to visitors without
access. Its owner can share the downloaded source ZIP instead.
Check prerequisites without installing anything with
`./scripts/setup_local_app.sh --check`.

After launch, grant Microphone permission when macOS asks. If text is not pasted into the active app, grant Accessibility permission to LWhis Dictation in System Settings and restart the app.

The first use downloads the selected public model; allow internet access and
time for this download. Recognition then runs locally. Keep the source folder
and `venv` in place: the generated app is not a standalone portable bundle.
For an agent-assisted installation, start with [docs/AGENT_SETUP.md](docs/AGENT_SETUP.md).

## Usage

1. Put the text cursor where you want text inserted.
2. Hold the right `Command` key for about 0.3 seconds.
3. Speak.
4. Release the key.
5. The transcript is pasted into the active field.

Hold `Shift` with right `Command` to use mixed English/Russian dictation.
Without `Shift`, dictation uses English. These shortcuts are also listed in the
app's **Shortcuts** menu.

Press left `Command` + `Shift` + `V` to copy Last Dictation and paste it into the current
text field. The text stays on the clipboard. Left `Command` + `V` remains normal
paste. Either `Shift` key works. This shortcut replaces the foreground app's
usual `Command` + `Shift` + `V` action while Dictation is running. If a dictation
is still recording or processing, the shortcut cancels it before pasting the
previous Last Dictation.

Press `Escape` to cancel a recording or pending transcription without pasting.
An ASR request already running may finish in the background; its result is ignored.

During dictation, LWhis can duck or mute system audio. This is configurable from the menu.

**Copy Last Dictation** copies the latest recognized text, including after an app
restart. The disabled line below it counts dictations that posted a paste
shortcut, including short and long recordings. It starts at zero on a new
installation and survives restarts. Older installations retain their historical
sample count as a starting value, which may omit earlier dictations.
**Last Dictations** lists the ten most recent accepted texts, newest first, with
timestamps and previews. Click an entry to copy its full text without pasting.
History survives restarts, includes text when automatic paste fails, and removes
the oldest entry when an eleventh dictation arrives. Silence and rejected results
do not replace history. The submenu is disabled until there is text to copy.
**Settings** contains the input, model, audio, and diagnostic controls.
You can change the focused text field while recognition is running; insertion
uses the field active when the text is ready. Longer dictations retain the
animated estimated progress HUD, which never delays insertion.
After listening, the HUD stays hidden until the server reports `Queuing...` or
`Transcribing...`. The recognition progress estimate learns separately for the
English and English/Russian modes from server processing time, excluding queue
wait and paste time.
If the shared ASR server reports a request queued, Dictation shows a static
`Queuing...` HUD until recognition starts. Queue-status checks
run in the background and never delay the paste.
After a queued short request starts recognition, its static `Transcribing...`
HUD remains visible until the result is ready.
Other short requests also keep the static HUD until the paste is posted; the HUD
does not delay insertion.
On a second decode pass, Dictation leaves the HUD hidden until the request is
queued or running. Its status check starts after 250 ms in the background; a
faster result pastes immediately without waiting for that check or a HUD blink.

Short utterances use the fast decode first. If its result fails the existing
quality filters, speech-supported audio (including subsecond replies) gets one
quality retry without the glossary prompt. Successful fast results do not wait
for that retry. Noise and result filters remain unchanged. This recovery is
Dictation-specific; Live retains its streaming and final decode policies.

Dictation result filtering reuses the speech-activity estimate from audio
preparation. Trimming silence does not shift the analysis windows and falsely
reject a short phrase. Speech-density limits and noise filters are unchanged.

**Settings > Readiness > Check Now** checks microphone permission, the selected
input, Accessibility permission, cached model files, ASR compatibility and the
running Dictation build. Hover a result for details or use **Copy Check Details**.
Checks run only on request and show their timestamp. They do not record audio,
test-paste, download or switch models, or display dialogs. A compatible server
can still be busy. These passive checks do not prove transcription quality or
successful insertion into a particular application.

Errors show a specific title and readable detail in the HUD for four seconds.
`Settings > Retry Last Dictation` reuses the single saved audio with the current
model and its saved language mode. Diagnostic audio history, when enabled, is
separate and cannot be retried from the menu.
Starting another dictation does not wait for that message to disappear.
**Last Issue** is in the main menu and retains the latest issue for the current
app session, including after the HUD disappears. Longer details wrap across menu
rows; **Copy Issue Details** copies the complete message without truncation.

## Local Data

Normal runtime data is stored under:

```text
~/Library/Application Support/LWhis Dictation/
```

One Last Dictation is retained locally as an archive containing `audio.wav` and
`metadata.json` (including recognized text):

```text
~/Library/Application Support/LWhis Dictation/Last Dictation/last_dictation.zip
```

Each new processed dictation replaces that record; cancelled or silent captures
leave it unchanged. Saving runs in the background after the paste attempt.
`Settings > Reveal Last Dictation` reveals the archive in Finder.
`Settings > Keep 5 Diagnostic Recordings` adds diagnostic metadata to the same
record and keeps five recent completed recordings under
`Last Dictation/Recent Recordings/`. It is off by default. These local files
include audio, ASR responses, and rejection reasons; the oldest is removed
as each new recording is saved. Audio retry still uses only the latest recording.

The ten-entry text history is stored separately in `Last Dictation/history.json`.
It contains no audio and works with diagnostic recording disabled. On first use,
it imports accepted texts still available in local diagnostic records and the
current Last Dictation. History updates in memory after the paste attempt, then
saves atomically in the background; reading the menu never reads files.

No cloud ASR service is used by this app.

## Build

```bash
scripts/build_app.sh
```

The generated bundle is `LWhis Dictation.app` and is intentionally ignored by git.

For a full local setup pass, use:

```bash
scripts/setup_local_app.sh
```

To add a Desktop shortcut to the locally built app bundle:

```bash
scripts/create_desktop_shortcut.sh
```

## Test

```bash
scripts/run_tests.sh
```

## Public Audit

```bash
scripts/audit_public_repo.sh
```

The audit checks publishable source for local runtime files, private paths,
token-like strings, and Cyrillic text. In Git it scans tracked and nonignored
new files and rejects tracked build output. Without `.git` it scans the extracted
source, excluding generated environments, bundles, and caches. It does not
require Git for ZIP installs. Only share a fresh source archive, not your
installed working folder, which may contain local data and build output.

## Documentation

- [Setup](docs/SETUP.md)
- [Agent-assisted setup](docs/AGENT_SETUP.md)
- [Development](docs/DEVELOPMENT.md)
- [Privacy](docs/PRIVACY.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [ASR server](docs/ASR_SERVER.md)
- [Roadmap](docs/ROADMAP.md)
- [Personal use notice](LICENSE.md)

## Companion Live Transcriber

The companion Live Transcriber app lives in `../lwhis-live`. It consumes the ASR server owned by this repository through the shared loopback ASR contract.
