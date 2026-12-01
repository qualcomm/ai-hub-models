# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

"""Find bare `#N` issue/PR references in a Breeze comment.

Breeze comments are posted on qcom-ai-hub/tetracode issues, where GitHub resolves
a bare `#5200` to tetracode#5200, not the ai-hub-models-internal PR the agent
meant. Every reference must name its repo, e.g. `qcom-ai-hub/ai-hub-models-internal#5200`.

Usage: python3 issue_refs.py <comment.md>
Prints one GitHub `::warning::` per bare reference; always exits 0.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

QUALIFY_HINT = (
    "Write every issue/PR reference with its repo: "
    "`qcom-ai-hub/ai-hub-models-internal#N` for PRs in this repo, "
    "`qcom-ai-hub/tetracode#N` for tetracode issues. Comments are posted on "
    "tetracode, so a bare `#N` links to tetracode#N. Write ordinals as `1.` or `No. 1`."
)

_FENCE = re.compile(r"^\s*(```|~~~)")
_INLINE_CODE = re.compile(r"`[^`]*`")
# A `#` preceded by a word char, `/`, `&` or `#` is part of owner/repo#N, a URL, an HTML entity or a heading.
_BARE_REF = re.compile(r"(?<![\w/&#])#(\d+)\b")


def find_bare_refs(markdown: str) -> list[tuple[int, str]]:
    """(line number, `#N`) for every bare reference outside code spans and fences."""
    refs = []
    in_fence = False
    for lineno, line in enumerate(markdown.splitlines(), start=1):
        if _FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        refs.extend(
            (lineno, f"#{m.group(1)}")
            for m in _BARE_REF.finditer(_INLINE_CODE.sub("", line))
        )
    return refs


def describe(refs: list[tuple[int, str]]) -> str:
    listed = ", ".join(f"{ref} (line {lineno})" for lineno, ref in refs)
    return f"Unqualified issue/PR references: {listed}. {QUALIFY_HINT}"


def main() -> None:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <comment.md>", file=sys.stderr)
        sys.exit(1)
    if refs := find_bare_refs(Path(sys.argv[1]).read_text()):
        print(f"::warning::{describe(refs)}")


if __name__ == "__main__":
    main()
