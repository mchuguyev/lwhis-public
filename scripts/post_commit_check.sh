#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ALLOW_DIRTY=0
if [[ "${1:-}" == "--allow-dirty" ]]; then
  ALLOW_DIRTY=1
elif [[ $# -gt 0 ]]; then
  echo "usage: scripts/post_commit_check.sh [--allow-dirty]" >&2
  exit 64
fi

fail() {
  echo "post-commit check failed: $*" >&2
  exit 1
}

git rev-parse --verify HEAD >/dev/null 2>&1 || fail "repository has no commits"

echo "Last commit:"
git log -1 --oneline
echo

echo "Files changed in last commit:"
git diff-tree --no-commit-id --name-only -r HEAD | sed 's/^/  /'
echo

scripts/audit_public_repo.sh
echo

status="$(git status --short)"
if [[ -n "$status" ]]; then
  echo "Working tree has uncommitted changes:"
  echo "$status" | sed 's/^/  /'
  echo
  if [[ "$ALLOW_DIRTY" -eq 0 ]]; then
    echo "Public snapshot: blocked until the local worktree is clean."
    exit 2
  fi
  echo "Dirty worktree allowed for this check because --allow-dirty was provided."
  echo
fi

cat <<'EOF'
Public snapshot decision required:
  - If this committed local Dictation change is tested, public-audited, useful,
    and worth sharing, offer to publish a public-safe snapshot to lwhis-public.
  - If not offering, state the reason in the final response.
  - Do not push to the public repository without explicit user confirmation.

Include one final-response line:
  Public snapshot: offered | not offered (<reason>) | blocked (<reason>)
EOF
