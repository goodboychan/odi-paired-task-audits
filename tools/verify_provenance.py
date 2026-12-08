#!/usr/bin/env python3
"""Check that every copied file still matches PROVENANCE.json and that no unlisted file was added.

Exit status 1 names each mismatch. Release scaffolding (this script, the README, the reproduction
script) is listed separately in PROVENANCE.json and is not part of the copied record.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    manifest = json.loads((ROOT / "PROVENANCE.json").read_text())
    listed = {row["path"]: row for row in manifest["files"]}
    problems = []
    for path, row in listed.items():
        target = ROOT / path
        if not target.is_file():
            problems.append(f"missing: {path}")
            continue
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if digest != row["sha256"]:
            problems.append(f"changed: {path}")
    allowed = set(listed) | set(manifest["release_files"])
    present = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.split("\n")
    problems += [f"unlisted: {path}" for path in present if path and path not in allowed]
    for line in problems:
        print(line)
    print(f"{len(listed)} files checked, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
