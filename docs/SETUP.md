# Setup

## Prerequisites

- macOS on Apple Silicon
- Native Python 3.12 with framework and headers (Homebrew recommended)
- Xcode Command Line Tools
- Internet for Python dependencies and the first model download; free disk space for the environment and model cache

Install [Xcode Command Line Tools](https://developer.apple.com/documentation/xcode/installing-the-command-line-tools/) if needed:

```bash
xcode-select --install
```

Wait for the macOS installer to finish. Then install [Homebrew](https://brew.sh/)
if it is not already installed, following its official instructions, and install
[Python 3.12](https://formulae.brew.sh/formula/python@3.12):

```bash
brew install python@3.12
```

Follow Homebrew's printed shell setup instructions if `brew` is not on PATH.
On a standard Apple Silicon installation you can also use
`/opt/homebrew/bin/brew install python@3.12`.
Do not use macOS's system Python or an Intel/Rosetta Python environment.
LWhis finds native Homebrew and Python.org framework installations in standard
locations, even when Finder's PATH does not include them. Setup reports missing
prerequisites; it does not silently install system software or use `sudo`.

## Accounts And Downloads

Installing a source ZIP supplied by the owner needs no GitHub account. Downloading
or cloning from GitHub requires repository access if the repository is private;
the name `lwhis-public` alone does not mean it is anonymously accessible. A 404
can mean missing access, not a broken installer. The owner can use GitHub's
**Code > Download ZIP** and share that archive unchanged with the recipient.

No Hugging Face account, token, API key, or paid subscription is required for the public
[Turbo](https://huggingface.co/mlx-community/whisper-large-v3-turbo) and
[Large V3](https://huggingface.co/mlx-community/whisper-large-v3-mlx) models.
Leave `HF_TOKEN` unset for normal installation.

Models are not included in the ZIP. The selected model downloads automatically
on first use and is cached locally; switching to an uncached model needs another
download. After dependencies and that model are available, recognition is local.
The companion Live app is optional; this repository already includes the shared
`lwhis_common` package and ASR server.

## Get The Source

1. Get the latest source ZIP from the owner, or [download it with repository access](https://github.com/mchuguyev/lwhis-public/archive/refs/heads/main.zip), and extract it.
2. Move the extracted folder out of Downloads to a permanent location, such as `~/Applications/lwhis-public-main`, before installation.
3. Double-click `Install.command` inside the folder, or run the Terminal command below.

No `git init` or separate Git install is needed for a current source ZIP. Git
cloning is optional and requires repository access:

```bash
git clone https://github.com/mchuguyev/lwhis-public.git lwhis
```

Keep the source folder, Python installation, and `venv` after setup. The local
app refers to them and is not portable by itself. Do not move the folder after
building; if you do, rebuild the environment and app in the new location.
Share the original source ZIP, not your installed folder or generated `.app`.

## Bootstrap

In Terminal, change to the extracted or cloned folder (you can drag its Finder
icon into Terminal after typing `cd `). Then run:

```bash
./scripts/setup_local_app.sh
```

It bootstraps dependencies, runs tests, builds the app, runs the public audit,
and launches the generated app bundle.
`Install.command` runs this same flow and keeps its Terminal window open so you
can read errors. If macOS prevents opening the downloaded command, inspect the
source and use the Terminal command above; do not disable macOS security globally.
To check prerequisites without downloads, installation, build, or launch:

```bash
./scripts/setup_local_app.sh --check
```

When updating an existing installation, quit Dictation and Live and stop their
ASR server before running setup. The installer refuses to modify a running
installation; check-only mode is safe while the apps are running.
The companion Live checkout is optional. Verification skips the shared-file
comparison only when the default sibling is absent; an existing incomplete or
diverged checkout still fails verification.

If you need the individual steps, run them as described below.

```bash
scripts/bootstrap_macos.sh
```

The script checks Apple Silicon, Python 3.12, and Xcode Command Line Tools. It
then creates `venv`, installs runtime dependencies, and runs a Python import
smoke test.

If Python 3.12 is installed in a non-standard location, pass it explicitly:

```bash
PYTHON_BIN=/absolute/path/to/python3.12 scripts/setup_local_app.sh
```

An explicit `PYTHON_BIN` must be Python 3.12; it is not silently replaced with
another interpreter. A broken or incompatible existing `venv` also stops setup
with recovery instructions rather than being overwritten.

## Build The App

```bash
scripts/build_app.sh
```

Expected result:

```text
Built .../LWhis Dictation.app/Contents/MacOS/LWhis Dictation (app_dictation.py)
```

## Launch

```bash
/usr/bin/open -W -g -j "LWhis Dictation.app"
```

To launch Dictation automatically at macOS login after building the app, run:

```bash
./venv/bin/python scripts/install_login_agents.py
```

This installs the Dictation login agent only. It does not configure other apps.

## Distribution Model

The source ZIP or clone is the distribution. `Install.command` is a convenience
launcher for local setup, not a signed standalone installer. The `.app` bundle
is machine-local build output and stays ignored by git.

### Older ZIP Workaround

Older source archives fail the public audit with `fatal: not a git repository`
and sometimes a misleading Cyrillic-text error. Prefer downloading the current
ZIP, which fixes this. If you must keep an older archive, run these commands
inside its extracted folder after installing the prerequisites:

```bash
git init
git add .
./scripts/setup_local_app.sh
```

This workaround creates local Git metadata only. No account, commit, or push is
needed. Do not apply it to a current ZIP; current setup handles archives directly.

## Permissions

macOS may ask for:

- Microphone: required to record dictation audio.
- Accessibility: required to paste text into the active app.
- Apple Events for Music: optional; only needed when audio ducking uses Apple Music volume fallback.

If Accessibility is granted while the app is already running, restart the app.
After model download completes, click a text field, hold right `Command`, speak,
and release to test English dictation. Hold `Shift` with right `Command` for mixed
English/Russian dictation.

## Verify

```bash
scripts/run_tests.sh
scripts/audit_public_repo.sh
```

## Wrapper Options

Skip tests:

```bash
scripts/setup_local_app.sh --skip-tests
```

Build and verify without launching the app:

```bash
scripts/setup_local_app.sh --no-launch
```
