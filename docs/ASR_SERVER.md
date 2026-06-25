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

Expected:

```json
{"status": "ok"}
```

## Ownership

Dictation may start the server in process-management helpers. The companion Live repository may also start this sibling server automatically, but the server implementation remains here.

## Shared Contract

Requests use `TranscribeRequest` from `asr.py` and JSON helpers from `asr_transport.py`. Keep these files synchronized with the Live repository.

## Restarting

If you suspect a stale server process:

```bash
pgrep -af "asr_server"
```

Quit apps first, then stop the stale server process if needed.
