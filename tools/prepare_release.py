#!/usr/bin/env python3
"""Verify a coordinated source release without stopping either application."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asr_client import ASRClient, ASRClientError
from asr_server_process import asr_server_endpoint
from lwhis_common.runtime_identity import source_identity, server_compatibility, server_is_idle


def release_commands(root, live):
    commands = [(root, [str(root / "venv/bin/python"), "-m", "unittest", "discover"])]
    if live is not None:
        commands.append((live, [str(live / "venv/bin/python"), "-m", "unittest", "discover"]))
    drift = [str(root / "venv/bin/python"), "tools/check_shared_drift.py"]
    if live is not None:
        drift.extend(["--sibling", str(live)])
    else:
        drift.append("--allow-missing-sibling")
    commands.extend([(root, drift), (root, ["./scripts/audit_public_repo.sh"])])
    return commands


def inspect_runtime(identity, *, endpoint=None, expected_server=None):
    client = ASRClient(endpoint or asr_server_endpoint(), timeout=1)
    try:
        health = client.health()
    except ASRClientError as exc:
        return {"status": "unavailable", "detail": str(exc), "idle": False}
    finally:
        client.close()
    compatibility = server_compatibility(health, identity, expected_server=expected_server or identity)
    return {"status": compatibility.status, "detail": compatibility.detail,
            "idle": server_is_idle(health), "runtime": health.get("runtime")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, default=ROOT.parent / "lwhis-live")
    parser.add_argument("--standalone", action="store_true", help="Verify Dictation without a Live checkout")
    parser.add_argument("--allow-dirty", action="store_true", help="Development verification, not a release")
    parser.add_argument("--runtime-only", action="store_true", help="Inspect versions without running tests")
    parser.add_argument("--require-running", action="store_true", help="Fail unless running ASR matches verified sources")
    args = parser.parse_args(argv)
    live = None if args.standalone else args.live.resolve()
    if live is not None and not (live / "app_live.py").exists():
        parser.error("Live checkout missing; use --live PATH or explicitly choose --standalone")
    roots = [ROOT] + ([live] if live is not None else [])
    identities = {str(root): source_identity(root, product="dictation" if root == ROOT else "live")
                  for root in roots}
    if live is not None and identities[str(ROOT)]["contract_id"] != identities[str(live)]["contract_id"]:
        print("Shared ASR contracts differ. Align sources before preparing a release.", file=sys.stderr)
        return 1
    if not args.runtime_only:
        if not args.allow_dirty:
            for root in roots:
                status = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                                        capture_output=True, text=True, check=True)
                if status.stdout.strip():
                    print(f"Uncommitted changes in {root.name}; commit first or use --allow-dirty.", file=sys.stderr)
                    return 1
        for cwd, command in release_commands(ROOT, live):
            print(f"Checking {cwd.name}: {' '.join(command)}", flush=True)
            try:
                subprocess.run(command, cwd=cwd, check=True, timeout=1800)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"Release verification failed: {exc}", file=sys.stderr)
                return 1
        for root in roots:
            if source_identity(root, product=identities[str(root)]["product"]) != identities[str(root)]:
                print("Sources changed during verification; run again.", file=sys.stderr)
                return 1
    runtime = inspect_runtime(identities[str(ROOT)], expected_server=source_identity(ROOT, product="asr"))
    print(json.dumps({"verified": not args.runtime_only, "release": not args.allow_dirty and not args.runtime_only,
                      "sources": {root.name: identities[str(root)] for root in roots}, "asr": runtime}, indent=2))
    print("No processes were stopped. Before activation, quit both apps and wait for all ASR work to finish.")
    print("An idle scheduler alone is not a restart lock. Re-run --runtime-only --require-running after activation.")
    return 2 if args.require_running and runtime["status"] != "ready" else 0


if __name__ == "__main__":
    raise SystemExit(main())
