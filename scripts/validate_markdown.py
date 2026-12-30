#!/usr/bin/env python3
"""Validate Physics Commons submission Markdown formatting and math hygiene."""
from __future__ import annotations

import json
import os
import re
import sys

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "0") not in ("", "0"):
    sys.stderr.write("Refusing to run with Python optimization enabled (-O / PYTHONOPTIMIZE).\n")
    sys.exit(2)

EXPECTED_HEADERS = [
    "### Problem",
    "### Which open part does this address?",
    "### Earlier submissions this builds on",
    "### Result",
    "### Claim",
    "### Checker verdict",
    "### Materials",
    "### AI trajectory",
    "### Sources used",
    "### Tools used",
    "### AI models and settings",
    "### Harness",
    "### Approximate AI working time",
    "### Tokens or cost",
    "### Contributors",
    "### Notes",
    "### Confirmation",
    "### Credit consent",
]


def check_file(path: str, require_issue_schema: bool = False) -> None:
    text = open(path, encoding="utf-8").read()
    errors: list[str] = []

    if "> ```math" in text:
        errors.append("Found forbidden '> ```math' block")

    if require_issue_schema:
        h3 = [ln for ln in text.splitlines() if ln.startswith("### ")]
        h4 = [ln for ln in text.splitlines() if ln.startswith("#### ")]
        if h3 != EXPECTED_HEADERS:
            errors.append(f"Header mismatch: got {len(h3)} h3 headers: {h3}")
        if h4:
            errors.append(f"Found forbidden #### headers: {h4}")
        # Check no nested ### inside code blocks or prose
        in_code = False
        for idx, ln in enumerate(text.splitlines(), 1):
            if ln.strip().startswith("```"):
                in_code = not in_code
            elif in_code and ln.lstrip().startswith("###"):
                errors.append(f"Nested ### inside code block at line {idx}")

    # Check balanced $$ and $ (ignoring code spans and fenced code blocks)
    stripped = re.sub(r"```.*?```", "", text, flags=re.S)
    stripped = re.sub(r"`[^`\n]+`", "", stripped)
    dd_count = len(re.findall(r"\$\$", stripped))
    if dd_count % 2 != 0:
        errors.append(f"Unbalanced $$ delimiters: count={dd_count}")
    no_dd = stripped.replace("$$", "")
    # Count unescaped single $
    singles = len(re.findall(r"(?<!\\)\$", no_dd))
    if singles % 2 != 0:
        errors.append(f"Unbalanced single $ delimiters: count={singles}")

    if errors:
        sys.stderr.write(f"MARKDOWN VALIDATION FAIL ({path}):\n  - " + "\n  - ".join(errors) + "\n")
        sys.exit(1)
    print(f"MARKDOWN VALIDATION PASS ({path}): dd={dd_count}, single_dollar={singles}")


def main() -> None:
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: validate_markdown.py [--issue] <file.md>...\n")
        sys.exit(1)
    args = sys.argv[1:]
    issue_mode = False
    if args[0] == "--issue":
        issue_mode = True
        args = args[1:]
    for p in args:
        check_file(p, require_issue_schema=issue_mode)


if __name__ == "__main__":
    main()
