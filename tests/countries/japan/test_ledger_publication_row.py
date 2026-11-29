"""The ledger's result-publication proxy row is measured (ticket #260).

docs/ledger.md carries "A JRA race's official result is published within 30 minutes of its post
time". Once development days have been logged with results polling (#225), the row is relabelled
from `track_bias_report.publication_lag_summary` aggregates. This pins the structure, not the
numbers: the label is `measured` or `single-run` (one weekend only), and the evidence cell cites
the ticket, the summary function, the logged dates and each aggregate key (count, median, p90, share
within 30 minutes) with a figure. No per-race figures belong in the row; aggregates only.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

LEDGER = Path(__file__).resolve().parents[3] / "docs" / "ledger.md"
CLAIM = "A JRA race's official result is published within 30 minutes of its post time"
LABELS = ("measured", "single-run")
NUMBER = r"-?\d+(?:\.\d+)?"


@pytest.fixture(scope="module")
def cells() -> list[str]:
    rows = [
        line
        for line in LEDGER.read_text(encoding="utf-8").splitlines()
        if line.startswith("|") and line[1:].lstrip().startswith(CLAIM)
    ]
    assert len(rows) == 1, "exactly one ledger row carries the claim"
    parts = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    assert len(parts) == 4, "claim | label | evidence | retest by"
    return parts


def test_the_row_is_no_longer_an_assumption(cells):
    assert cells[1] in LABELS, cells[1]


def test_the_evidence_cites_the_ticket_the_function_and_the_dates(cells):
    evidence = cells[2]
    assert "#260" in evidence
    assert "publication_lag_summary" in evidence
    assert re.search(r"\b20\d\d-\d\d-\d\d\b", evidence), "the logged dates"
    assert "No day has been logged" not in evidence, "the stale pre-measurement sentence is gone"


@pytest.mark.parametrize(
    ("aggregate", "pattern"),
    [
        ("count", rf"\b(?:n|count|races)\b\s*[=:]?\s*{NUMBER}"),
        ("median", rf"median(?:\s+(?:is|of|at|about|lag))*\W{{0,15}}{NUMBER}"),
        ("p90", rf"\bp90(?:\s+(?:is|of|at|about|lag))*\W{{0,15}}{NUMBER}"),
        (
            "share within 30 min",
            rf"share within 30 min\w*(?:\s+(?:is|of|at|about))*\W{{0,15}}{NUMBER}",
        ),
    ],
)
def test_the_evidence_carries_each_aggregate_with_a_figure(cells, aggregate, pattern):
    assert re.search(pattern, cells[2], re.IGNORECASE), aggregate


def test_the_row_still_names_how_to_retest_it(cells):
    assert cells[3]
