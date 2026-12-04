"""D9 amended by the owner on 2026-12-04 (ticket #1142) in docs/problem-statement.md.

Pinned loosely (key tokens, not wording): the D9 block, from `OWNER DECISION (D9):` to
`OWNER DECISION (D10):`, keeps its original answer and gains a paragraph starting
`Amended 2026-12-04 (owner` after it; the decisions table's D9 row is marked
`(amended 2026-12-04, owner)`; the change log has a dated `- 2026-12-04: D9 amended` line.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
STATEMENT = REPO_ROOT / "docs" / "problem-statement.md"
AMENDMENT_START = re.compile(r"^Amended 2026-12-04 \(owner", re.MULTILINE)


def statement() -> str:
    return STATEMENT.read_text(encoding="utf-8")


def d9_block() -> str:
    text = statement()
    start = text.index("OWNER DECISION (D9):")
    end = text.index("OWNER DECISION (D10):", start)
    return text[start:end]


def flat(text: str) -> str:
    """Line wraps folded to single spaces, so a token split across lines still matches."""
    return " ".join(text.split())


def test_d9_carries_the_2026_12_04_amendment_after_its_original_answer():
    block = d9_block()
    match = AMENDMENT_START.search(block)
    assert match, "the D9 block has no paragraph starting 'Amended 2026-12-04 (owner'"

    # amend, never rewrite: the signed answer is still there, ahead of the amendment
    original = flat(block[: match.start()])
    assert "Answer: Fold unit quarter" in original
    assert "5 seasons minimum" in original

    amendment = flat(block[match.start() :])
    lowered = amendment.lower()
    # (a) the level-2 stack: 8 quarters of member predictions
    assert re.search(r"\b8 quarters\b", amendment), "no '8 quarters' in the amendment"
    assert "stack" in lowered
    # (b) crowd-only late layers: their own registered warm-up
    assert "crowd-only" in lowered
    assert "late" in lowered
    assert re.search(r"warm-?\s?up", lowered), "no warm-up in the amendment"
    assert "regist" in lowered
    # (c) members' training back to the first JRA-VAN board
    assert "2003-10-04" in amendment
    # the rest of D9 stands
    assert re.search(r"rest of D9", amendment), "the amendment does not say the rest of D9 stands"
    assert "unchanged" in lowered


def test_the_decisions_table_marks_d9_amended():
    rows = [line for line in statement().splitlines() if line.startswith("| D9 |")]
    assert len(rows) == 1, f"expected one D9 row in the decisions table, found {len(rows)}"
    assert "(amended 2026-12-04, owner)" in rows[0]


def test_the_change_log_records_the_d9_amendment():
    text = statement()
    log = text[text.index("## Change log") :]
    lines = [line for line in log.splitlines() if line.startswith("- 2026-12-04: D9 amended")]
    assert lines, "the change log has no '- 2026-12-04: D9 amended' line"
