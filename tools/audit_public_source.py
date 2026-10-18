"""Audit publishable source in a Git checkout or an extracted source archive."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys


PRIVATE = re.compile(r"/Users/Mikhail_Chuguev|~/epam/SB|EPAM|Second Brain|hf_[A-Za-z0-9_]{10,}")
RUNTIME = re.compile(r"^(settings(?:\..*)?\.json|.*\.(?:wav|mp3|m4a|flac|pem|key)|lwhis(?:per)?\.log|audio_duck_state\.json|\.env(?:\..*)?)$")
CACHES = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
ROOT_OUTPUTS = {"venv", ".venv", "build", "dist"}
PATTERN_DEFINITIONS = {"tools/audit_public_source.py", "scripts/audit_public_repo.sh"}


def source_files(root):
    # An archive nested inside another repository must not scan its parent.
    if os.path.lexists(root / ".git"):
        result = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        return sorted({os.fsdecode(name) for name in result.stdout.split(b"\0") if name}), "Git checkout"

    files = []
    for directory, dirs, names in os.walk(root, followlinks=False, onerror=raise_walk_error):
        relative = Path(directory).relative_to(root)
        for name in list(dirs):
            if name in CACHES or name.endswith(".egg-info") or (relative == Path(".") and (name in ROOT_OUTPUTS or name.endswith(".app"))):
                dirs.remove(name)
            elif (Path(directory) / name).is_symlink():
                files.append(str(relative / name))
                dirs.remove(name)
        files.extend(str(relative / name) for name in names if name != ".DS_Store" and not name.endswith((".pyc", ".pyo")))
    return sorted(files), "source archive"


def raise_walk_error(error):
    raise error


def audit(root):
    files, mode = source_files(root)
    problems = []
    for relpath in files:
        relative = Path(relpath)
        if relative.is_absolute() or ".." in relative.parts:
            problems.append(f"{relpath}: invalid source path")
            continue
        if any(part.endswith(".app") for part in relative.parts) or relative.parts[0] in ROOT_OUTPUTS:
            problems.append(f"{relpath}: generated output included in source")
            continue
        if RUNTIME.fullmatch(relative.name):
            problems.append(f"{relpath}: local runtime or secret file included in source")
            continue
        if any((root / Path(*relative.parts[:index])).is_symlink() for index in range(1, len(relative.parts) + 1)):
            problems.append(f"{relpath}: source symlink is not auditable")
            continue
        try:
            content = (root / relative).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        except OSError:
            problems.append(f"{relpath}: source file could not be read")
            continue
        for lineno, line in enumerate(content.splitlines(), 1):
            if relpath not in PATTERN_DEFINITIONS and PRIVATE.search(line):
                problems.append(f"{relpath}:{lineno}: private path or token-like value")
            if any("\u0400" <= char <= "\u04ff" for char in line):
                problems.append(f"{relpath}:{lineno}: Cyrillic text")
    return problems, mode, len(files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    if not args.root.is_dir():
        print("Public audit failed: source directory does not exist", file=sys.stderr)
        return 1
    try:
        problems, mode, count = audit(args.root.resolve())
    except (OSError, subprocess.SubprocessError):
        print("Public audit failed: cannot enumerate source files", file=sys.stderr)
        return 1
    if problems:
        print("\n".join(problems), file=sys.stderr)
        print("Public audit failed", file=sys.stderr)
        return 1
    print(f"Public repository audit: OK ({mode}, {count} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
