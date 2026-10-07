# Local ASR Server

The local ASR server is owned by this repository and provides a loopback transcription API for local apps.

The health response includes a frozen runtime identity and `request_cancellation`.
ASR build IDs include server/backend dependencies, not Dictation HUD or auxiliary
packaging tools. The common contract ID remains shared between both products.

`POST /v1/cancel` with `{"request_id": "..."}` cancels a queued request before
inference, including a cancellation that arrives before submission. An active
decode is never interrupted. Dictation sends this best-effort request asynchronously
on Escape; older servers may return 404 and the client still prevents late paste.

## Endpoint

Default URL:

```text
http://127.0.0.1:17654
```

Override with:

```bash
export LWHIS_ASR_SERVER_URL="http://127.0.0.1:17654"
```

## Health Check

```bash
curl http://127.0.0.1:17654/health
```

The response includes status, retry-safety capability, and queue state:

```json
{"status": "ok", "request_deduplication": true, "scheduler": {"pending": 0, "max_pending": 64, "running": false, "closed": false}}
```

## Ownership

Dictation may start the server in process-management helpers. The companion Live repository may also start this sibling server automatically, but the server implementation remains here.

## Shared Contract

Requests use `TranscribeRequest` from `asr.py` and JSON helpers from `asr_transport.py`. Keep these files synchronized with the Live repository.
Dictation can query `GET /v1/request-status?request_id=...` while a request is
in flight. It returns `queued`, `running`, `completed`, or `unknown`; this is
the current state, not a prediction of queue duration. Status reads do not
run inference. Older servers without this optional endpoint leave the HUD's
neutral `Preparing...` state visible until the request finishes.

## Scheduling And Cancellation

Inference is serialized. High-priority work runs before waiting bulk work, but
does not preempt a decode already using the model. The queue holds at most 64
pending requests, with four places reserved for high-priority work. A full queue
returns HTTP 503 instead of starting local fallback inference.

Pending jobs have a 900-second waiting deadline. Expired jobs return HTTP 504 and
never call the backend. A client disconnect cancels a job only while it is still
waiting; an active decode finishes normally, preserving model/cache ownership
and allowing a lost-response retry to recover the cached result. Shutdown cancels
pending work without interrupting active inference.

Request IDs coalesce retries for the same payload. Errors are retained as receipts
without exception tracebacks, so they do not retain audio buffers or handlers.
These policies apply to Dictation and Live requests through the shared server.

## Restarting

Prepare a coordinated source release from the Dictation repository:

```bash
venv/bin/python tools/prepare_release.py
```

This runs both test suites, shared drift validation and the public-source audit.
It checks that production sources did not change during verification, then
reports each source build and the running ASR build. It does not pull, publish,
download models, modify the clipboard or stop processes. Use `--live PATH` for a
custom Live checkout, `--standalone` without Live, or `--allow-dirty` for development
verification that is explicitly not labeled a release.

`/health.runtime` contains protocol version 1, content-based build and shared
contract IDs, an optional Git revision, PID and start time. These values are
captured once when the server starts; updating source files does not make an old
process claim to run the new build. Public snapshots and private checkouts with
identical runtime sources share content IDs, regardless of Git history. These
are source identities, not signatures or attestations of installed dependencies.
The metadata is additive; older clients continue to work. Missing metadata means
"unknown", not "compatible". Diagnostics do not add a health request to dictation.

After explicitly activating an update while both products are idle, verify it:

```bash
venv/bin/python tools/prepare_release.py --runtime-only --require-running
```

This exits nonzero for an unreachable, unversioned, mismatched or stale server.
An idle scheduler is only an observation, not a restart lock. Quit both clients
before stopping a shared server so recording or offline work cannot race restart.

Before restarting after coordinated Live/Dictation changes, run both product
test suites and the shared drift checker. The server-owned integration suite
also exercises Dictation, Live streaming/local agreement/stabilizer, and Live
offline consumers against an isolated injected server, with both transports:

```bash
venv/bin/python -m unittest tests.test_asr_cross_product_compatibility
```

It checks speech-supported text, silent-tail cleanup, raw-result preservation,
request-ID retry deduplication, and product-private import isolation. Live cases
are skipped in a standalone public checkout without the companion source repo;
set `LWHIS_LIVE_ROOT` for a custom Live checkout location.

Check `/health` for `scheduler.running == false` and `scheduler.pending == 0`
before stopping the shared ASR process. Recheck immediately before termination.
Do not restart it during an active recording or offline processing job.

If you suspect a stale server process:

```bash
pgrep -af "asr_server"
```

Quit apps first, then stop the stale server process if needed.
