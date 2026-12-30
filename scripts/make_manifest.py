#!/usr/bin/env python3
"""Generate deterministic SHA-256 manifest.json for the repository."""
from __future__ import annotations

import hashlib
import json
import os
import sys

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "0") not in ("", "0"):
    sys.stderr.write("Refusing to run with Python optimization enabled (-O / PYTHONOPTIMIZE).\n")
    sys.exit(2)

EXCLUDE_NAMES = {"manifest.json", "verify_pc2346"}
EXCLUDE_DIRS = {".git", "__pycache__"}


def main() -> None:
    files: dict[str, str] = {}
    for root, dirs, names in os.walk("."):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDE_DIRS)
        for name in sorted(names):
            if name in EXCLUDE_NAMES or name.endswith((".pyc", ".pyo")):
                continue
            full = os.path.join(root, name)
            rel = os.path.relpath(full, ".").replace(os.sep, "/")
            h = hashlib.sha256(open(full, "rb").read()).hexdigest()
            files[rel] = h
    out = {
        "problem": "PC-2346",
        "schema": "pc-manifest/1",
        "file_count": len(files),
        "files": files,
    }
    with open("manifest.json", "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"WROTE manifest.json with {len(files)} files.")


if __name__ == "__main__":
    main()
