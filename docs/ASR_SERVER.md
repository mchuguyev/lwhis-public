# Local ASR Server

The local ASR server is owned by this repository and provides a loopback transcription API for local apps.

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
