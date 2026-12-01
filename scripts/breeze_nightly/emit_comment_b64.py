# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

"""Emit a Breeze analyst comment base64-encoded with recovery markers.

Used by the nightly-analyze and scorecard-analyze Breeze agents in their Step 5.
The Breeze allowlist permits `Bash(python3:*)` but not `echo` / `base64` /
compound shell, so a single-command Python emit is the only reliable path. The
downstream poster job recovers the file from the agent job's log with
`extract_comment_from_log.py` and posts it via `gh issue comment`.

A comment with a bare `#N` reference is rejected (exit 2) so the agent fixes it
and emits again; see issue_refs.py.
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

from issue_refs import describe, find_bare_refs

BEGIN = "===BREEZE_COMMENT_B64_BEGIN==="
END = "===BREEZE_COMMENT_B64_END==="


def main() -> None:
    if len(sys.argv) not in (2, 3):
        print(f"usage: {sys.argv[0]} <comment.md> [tag]", file=sys.stderr)
        sys.exit(1)
    data = Path(sys.argv[1]).read_bytes()
    if refs := find_bare_refs(data.decode(errors="replace")):
        print(
            f"NOT EMITTED. {describe(refs)} Fix {sys.argv[1]} and run this command again.",
            file=sys.stderr,
        )
        sys.exit(2)
    # A tag lets one agent run emit several comments (e.g. one per nightly issue).
    suffix = f":{sys.argv[2]}" if len(sys.argv) == 3 else ""
    print(f"{BEGIN[:-3]}{suffix}===")
    print(base64.b64encode(data).decode())
    print(f"{END[:-3]}{suffix}===")


if __name__ == "__main__":
    main()
