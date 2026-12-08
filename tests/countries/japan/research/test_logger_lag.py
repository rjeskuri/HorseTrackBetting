"""Ticket #1257: the logger lag model by official stamp, on synthetic data only.

Contract pinned here for `horsetrack.countries.japan.research.logger_lag` (new; #791's
`board_lag` and its family `japan-board-lag-v1` stay as they are, in the record):

- `FAMILY_ID == "japan-logger-lag-v1"`, `family_spec() -> dict` (frozen with
  `Registry.freeze_family(FAMILY_ID, family_spec())`), `LAG_FILE == "logger-board-lag.json"`.
- `logged_boards(logged) -> pd.DataFrame`: `logged` is raw venue-log rows (`odds_log.read_rows`,
  ISO text instants) in a frame. A board is one (race_id, pool, stamp_utc), `stamp_utc` the row's
  `source_update_utc` (the page clock) floored to the minute; a capture without one (the final
  board, 最終オッズ) is no board; `__pool__` rows never make or price a board. One output row per
  board with `first_fetch_utc` (the earliest `fetched_utc` among its captures: repeated polls
  count once, whatever their order), `delay_s` (first fetch minus stamp, seconds), `status`
  ("ok" or "quarantined") and `reason` (None, or "conflicting_captures" when two captures of the
  stamp price a combination differently). Boards are never keyed or merged by price: two stamps
  with identical prices are two boards, each with its own first fetch.
- `lag_summary(boards, posts) -> dict` (`posts`: race_id -> post, UTC): `lag_s` (int) the
  numpy-linear 0.75 quantile of the delays of the "ok" WIN boards stamped 6 or more minutes before
  their post, rounded up to a multiple of 15 s; `post_close_min` (int) the smallest whole m >= 2
  such that no "ok" WIN board stamped m or more minutes before its post was first fetched after
  the post; `pools` (pool -> {"lag_s", "post_close_min", ...}, the same rules on that pool's
  boards); `n_quarantined`. Quarantined boards enter neither statistic.
- `write_lag_file(summary, path=None) -> Path`: JSON at `path`, default
  `$HORSETRACK_DATA_DIR/reports/logger-board-lag.json`, holding lag_s, post_close_min, pools,
  family_id and run_id; through `write_report`, so a path inside the repository is refused
  (`LicensedOutputInRepo`).
- The selection rule's loader `board.snapshot.load_board_lag(path=None, *, pool=None)` reads the
  logger lag file when it exists (else #791's `jravan-board-lag.json`, unchanged), and with
  `pool` that pool's entry of `pools` when the file supplies one, else the top-level values.
- `run(requested=None) -> dict` (`lag_file`, `report`, `identity_file`) and
  `horsetrack japan logger-lag run [--day YYYY-MM-DD ...]`: refuses (non-zero exit) before any file
  is opened unless the family is frozen with `family_spec()`; the logged days from 2026-11-28 (the
  first day with fetch times) in `odds_snapshots/jra/`, a holdout day never opened; post times
  from the venue sidecars; writes the lag file, the private report and the identity file (JSON:
  `conflicts`, each with source, race_id, pool, stamp_utc and causes, and `missed`, the carrier
  boards the logger never fetched) under the data directory; one registry record per run,
  "scored", or "failed" when no logged board is found.

Rulings (the test-author's, reversible): see the PR notes; each is restated where it is pinned.

Expected values are worked out by hand from the plans below (and numpy's percentile), never from
the module under test. D21: every number is made up.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import json
import math
import random
import subprocess
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import default_registry
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.board import snapshot
from horsetrack.countries.japan.logger.compact import SCHEMA
from horsetrack.countries.japan.research import logger_lag
from horsetrack.countries.japan.research.logger_lag import (
    lag_summary,
    logged_boards,
    write_lag_file,
)

from logger_lag_support import at, capture, jravan_rows, logged_frame, spy_opens, ts

REPO_ROOT = Path(__file__).resolve().parents[4]
DATA_VAR = "HORSETRACK_DATA_DIR"
D = date(2026, 11, 28)
R1, R2 = "jra:2026-11-28:TOK:01", "jra:2026-11-28:TOK:02"
POST1, POST2 = at(D, 1, 10), at(D, 1, 40)
S1, S2, S3 = at(D, 0, 58), at(D, 1, 2), at(D, 1, 5)
W1 = {"1": 3.2, "2": 5.4, "3": 8.0}
W2 = {"1": 3.1, "2": 5.6, "3": 8.2}
W3 = {"1": 3.0, "2": 5.8, "3": 8.5}
P1 = {"1": (1.2, 1.5), "2": (1.6, 2.1), "3": (2.0, 2.8)}
P2 = {"1": (1.1, 1.4), "2": (1.7, 2.3), "3": (2.1, 3.0)}


def s(seconds: float) -> timedelta:
    return timedelta(seconds=seconds)


def by_board(out: pd.DataFrame) -> dict[tuple[str, str, pd.Timestamp], dict]:
    rows: dict[tuple[str, str, pd.Timestamp], dict] = {}
    for row in out.to_dict("records"):
        key = (str(row["race_id"]), str(row["pool"]), ts(row["stamp_utc"]))
        assert key not in rows, f"board {key} appears twice"
        rows[key] = row
    return rows


# --------------------------------------------------------------------------- logged boards


def test_a_logged_board_is_its_official_stamp_and_its_delay_the_first_fetch():
    rows = (
        capture(R1, "WIN", S1, S1 + s(20), W1)
        + capture(R1, "WIN", S1, S1 + s(50), W1)  # a repeated poll of the same stamp
        + capture(R1, "WIN", S2, S2 + s(35), W2)
        + capture(R1, "WIN", S2, S2 + s(65), W2)
        + capture(R1, "WIN", S1, S2 + s(80), W1)  # a late response carrying the older stamp
        + capture(R1, "WIN", S3, S3 + s(50), W3)
        + capture(R1, "WIN", None, POST1 + s(120), W3, final=True)  # the final board: no board
        + capture(R1, "PLACE", S1, S1 + s(70), P1)
        + capture(R1, "PLACE", S1, S1 + s(100), P1)
        + capture(R1, "PLACE", S2, S2 + s(65), P2)
        + capture(R2, "WIN", at(D, 1, 30), at(D, 1, 30, 12), W2)
    )
    random.Random(7).shuffle(rows)  # the log's order is not the fetch order

    out = by_board(logged_boards(logged_frame(rows)))

    expected = {
        (R1, "WIN", S1): 20.0,
        (R1, "WIN", S2): 35.0,
        (R1, "WIN", S3): 50.0,
        (R1, "PLACE", S1): 70.0,
        (R1, "PLACE", S2): 65.0,
        (R2, "WIN", at(D, 1, 30)): 12.0,
    }
    assert set(out) == {(r, p, ts(t)) for r, p, t in expected}, "one board per stamp and pool"
    for (race, pool, stamp), delay in expected.items():
        row = out[(race, pool, ts(stamp))]
        assert row["delay_s"] == pytest.approx(delay), (race, pool, stamp)
        assert ts(row["first_fetch_utc"]) == ts(stamp + s(delay))
        assert row["status"] == "ok"


def test_identical_prices_at_two_stamps_are_two_boards_each_with_its_own_first_fetch():
    """Astra's finding 3: matched by price, the board stamped S2 takes the capture of S1 (the same
    prices) and its delay goes negative. By stamp, each board keeps its own first fetch."""
    rows = (
        capture(R1, "WIN", S1, S1 + s(30), W1)
        + capture(R1, "WIN", S1, S1 + s(60), W1)
        + capture(R1, "WIN", S2, S2 + s(40), W1)  # JRA re-stamped the board, prices unchanged
        + capture(R1, "WIN", S2, S2 + s(70), W1)
    )
    out = by_board(logged_boards(logged_frame(rows)))
    assert set(out) == {(R1, "WIN", ts(S1)), (R1, "WIN", ts(S2))}
    assert out[(R1, "WIN", ts(S1))]["delay_s"] == pytest.approx(30.0)
    assert out[(R1, "WIN", ts(S2))]["delay_s"] == pytest.approx(40.0)
    assert ts(out[(R1, "WIN", ts(S2))]["first_fetch_utc"]) == ts(S2 + s(40))
    assert all(row["status"] == "ok" for row in out.values())


W2_MOVED = {**W2, "2": 5.9}  # one runner priced differently under the same stamp


@pytest.mark.parametrize(
    ("captures", "status", "reason", "delay"),
    [
        pytest.param(
            [(S2, 20, W2), (S2, 50, W2_MOVED)], "quarantined", "conflicting_captures", None,
            id="two polls of one stamp disagree",
        ),
        pytest.param(
            [(S2, 20, W2), (S2, 50, W2)], "ok", None, 20.0, id="two polls of one stamp agree"
        ),
        pytest.param(
            [(S2, 35, W2), (S2 + s(30), 50, W2_MOVED)], "quarantined", "conflicting_captures",
            None, id="two page clocks floor to one minute, prices differ",
        ),
        pytest.param(
            [(S2, 35, W2), (S2 + s(30), 50, W2)], "ok", None, 35.0,
            id="two page clocks floor to one minute, prices agree",
        ),
    ],
)  # fmt: skip
def test_price_equality_validates_a_stamp_and_never_establishes_one(
    captures, status, reason, delay
):
    """A stamp whose captures disagree is not one board: it is kept, quarantined with its reason,
    never dropped and never merged into another stamp; a clean stamp beside it is untouched."""
    rows = capture(R1, "WIN", S1, S1 + s(25), W1)
    for clock, after_s, prices in captures:
        rows += capture(R1, "WIN", clock, S2 + s(after_s), prices)

    out = by_board(logged_boards(logged_frame(rows)))

    assert set(out) == {(R1, "WIN", ts(S1)), (R1, "WIN", ts(S2))}
    row = out[(R1, "WIN", ts(S2))]
    assert row["status"] == status
    assert (row["reason"] if isinstance(row["reason"], str) else None) == reason
    if delay is not None:
        assert row["delay_s"] == pytest.approx(delay)
    clean = out[(R1, "WIN", ts(S1))]
    assert clean["status"] == "ok" and clean["delay_s"] == pytest.approx(25.0)


# --------------------------------------------------------------------------- lag summary

BOARD_COLUMNS = ("race_id", "pool", "stamp_utc", "first_fetch_utc", "delay_s", "status", "reason")
POSTS = {R1: POST1, R2: POST2}
# (race, pool, minutes to post, delay s, status); the plain plan
PLAN = [
    (R1, "WIN", 12, 10, "ok"),
    (R1, "WIN", 8, 20, "ok"),
    (R1, "WIN", 6, 30, "ok"),
    (R1, "WIN", 5, 80, "ok"),  # under T-6: not in lag_s
    (R1, "WIN", 3, 200, "ok"),  # first fetched after the post (180 s)
    (R1, "WIN", 7, 500, "quarantined"),  # would move lag_s to 60 and post_close_min to 8
    (R2, "WIN", 9, 58, "ok"),
    (R2, "WIN", 2, 10, "ok"),
    (R1, "PLACE", 12, 15, "ok"),
    (R1, "PLACE", 8, 75, "ok"),
]
LATER = {  # the second plan: the counted WIN delays 30 s later, and a T-5 board seen after post
    (R1, "WIN", 12): 40,
    (R1, "WIN", 8): 50,
    (R1, "WIN", 6): 60,
    (R2, "WIN", 9): 88,
    (R1, "WIN", 5): 320,
}


def boards_frame(plan) -> pd.DataFrame:
    rows = []
    for race, pool, mtp, delay, status in plan:
        stamp = POSTS[race] - timedelta(minutes=mtp)
        reason = "conflicting_captures" if status == "quarantined" else None
        rows.append((race, pool, ts(stamp), ts(stamp + s(delay)), float(delay), status, reason))
    frame = pd.DataFrame(rows, columns=list(BOARD_COLUMNS))
    frame["delay_s"] = frame["delay_s"].astype("float64")
    return frame


def later_plan():
    return [(r, p, m, LATER.get((r, p, m), d), st) for r, p, m, d, st in PLAN]


def reference_lag(plan, pool: str) -> int:
    delays = [d for _, p, m, d, st in plan if p == pool and st == "ok" and m >= 6]
    value = float(np.percentile(delays, 75, method="linear"))
    return int(math.ceil(value / 15) * 15)


def reference_post_close(plan, pool: str) -> int:
    after = [m for _, p, m, d, st in plan if p == pool and st == "ok" and d > m * 60]
    return max([2] + [int(math.floor(m)) + 1 for m in after])


@pytest.mark.parametrize(
    ("plan", "win", "place"),
    [
        pytest.param(PLAN, (45, 4), (60, 2), id="plain"),  # WIN [10, 20, 30, 58] -> 37 -> 45
        pytest.param(later_plan(), (75, 6), (60, 2), id="later"),  # [40, 50, 60, 88] -> 67 -> 75
    ],
)
def test_the_lag_is_the_frozen_quantile_of_the_ok_win_boards_with_pools_alongside(plan, win, place):
    assert (reference_lag(plan, "WIN"), reference_post_close(plan, "WIN")) == win
    assert (reference_lag(plan, "PLACE"), reference_post_close(plan, "PLACE")) == place

    summary = lag_summary(boards_frame(plan), POSTS)

    assert (summary["lag_s"], summary["post_close_min"]) == win
    assert isinstance(summary["lag_s"], int) and isinstance(summary["post_close_min"], int)
    pools = summary["pools"]
    assert (pools["WIN"]["lag_s"], pools["WIN"]["post_close_min"]) == win
    assert (pools["PLACE"]["lag_s"], pools["PLACE"]["post_close_min"]) == place
    assert summary["n_quarantined"] == 1


# --------------------------------------------------------------------------- the lag file


def a_summary() -> dict:
    return {**lag_summary(boards_frame(PLAN), POSTS), "family_id": logger_lag.FAMILY_ID,
            "run_id": "r1"}  # fmt: skip


def test_the_lag_file_is_versioned_private_and_read_by_the_selection_rule(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setenv(DATA_VAR, str(data))
    old = data / "reports" / "jravan-board-lag.json"  # #791's file, a different lag
    old.parent.mkdir(parents=True)
    old.write_text(json.dumps({"lag_s": 75, "post_close_min": 2}), encoding="utf-8")
    assert snapshot.load_board_lag() == snapshot.BoardLag(lag_s=75, post_close_min=2)

    path = write_lag_file(a_summary())

    assert Path(path).resolve() == (data / "reports" / "logger-board-lag.json").resolve()
    written = json.loads(Path(path).read_text(encoding="utf-8"))
    # #1300 may freeze the banded statistic as a family of its own (v1 stays in the record)
    assert written["family_id"] == logger_lag.FAMILY_ID
    assert written["run_id"] == "r1"
    assert (written["lag_s"], written["post_close_min"]) == (45, 4)
    assert written["pools"]["PLACE"]["lag_s"] == 60

    # the selection rule reads the new version, per pool where it is supplied
    assert snapshot.load_board_lag() == snapshot.BoardLag(lag_s=45, post_close_min=4)
    assert snapshot.load_board_lag(pool="WIN") == snapshot.BoardLag(lag_s=45, post_close_min=4)
    assert snapshot.load_board_lag(pool="PLACE") == snapshot.BoardLag(lag_s=60, post_close_min=2)
    assert snapshot.load_board_lag(pool="QUINELLA") == snapshot.BoardLag(45, 4)  # not supplied
    assert snapshot.load_board_lag(old) == snapshot.BoardLag(lag_s=75, post_close_min=2)

    elsewhere = write_lag_file(a_summary(), tmp_path / "other" / "lag.json")
    assert json.loads(Path(elsewhere).read_text(encoding="utf-8"))["run_id"] == "r1"


@pytest.mark.parametrize("where", [".", "docs"])
def test_a_lag_file_inside_the_repository_is_refused(where, tmp_path, monkeypatch):
    monkeypatch.setenv(DATA_VAR, str(tmp_path / "data"))
    target = REPO_ROOT / where / f".logger-lag-test-{uuid.uuid4().hex[:8]}.json"
    try:
        with pytest.raises(LicensedOutputInRepo):
            write_lag_file(a_summary(), target)
        assert not target.exists()
    finally:
        target.unlink(missing_ok=True)


# --------------------------------------------------------------------------- the run

D1, HELD, D2, OLD = date(2026, 11, 28), date(2026, 11, 29), date(2026, 11, 30), date(2026, 11, 22)
# race_id -> (post, [(minutes to post of a logged WIN board, its first-fetch delay in s)])
RUN_PLAN: dict[str, tuple[datetime, list[tuple[int, int]]]] = {
    "jra:2026-11-28:TOK:01": (at(D1, 1, 10), [(12, 20), (8, 35), (6, 50), (3, 200)]),
    "jra:2026-11-30:KYO:01": (at(D2, 2, 0), [(10, 70), (7, 25)]),
    # before the first day with fetch times: would make lag_s 75 and post_close_min 5
    "jra:2026-11-22:TOK:01": (at(OLD, 1, 10), [(10, 400), (4, 400)]),
}
RUN_LAG, RUN_POST_CLOSE = 60, 4  # [20, 35, 50, 70, 25] -> q75 50 -> 60; T-3 seen after the post
REPEAT_S = 5
JV_RACE = "jra:2026-11-28:TOK:01"
GARBAGE = b"not a log: a holdout day's file is never opened\n"


def run_prices(race_id: str, board: int) -> dict[str, float]:
    base = 2.0 + 0.5 * sorted(RUN_PLAN).index(race_id)
    return {"1": round(base + 0.1 * board, 1), "2": round(base + 3 + 0.2 * board, 1),
            "3": round(base + 7 + 0.3 * board, 1)}  # fmt: skip


def write_logs(data: Path, race_id: str, post: datetime, boards, *, stamped: bool = True) -> None:
    day, venue, number = race_id.split(":")[1], race_id.split(":")[2], int(race_id.split(":")[3])
    log = data / "odds_snapshots" / "jra" / day / f"{venue}.jsonl.gz"
    captures = []
    for b, (mtp, delay) in enumerate(boards):
        stamp = post - timedelta(minutes=mtp)
        for extra in (0, REPEAT_S):
            fetched = stamp + s(delay + extra)
            clock = stamp if stamped else None
            rows = capture(
                race_id, "WIN", clock, fetched, run_prices(race_id, b), final=not stamped
            )
            captures.append((fetched, rows))
    for _, rows in sorted(captures, key=lambda c: c[0]):
        odds_log.append_capture(log, rows)
    odds_log.write_post_times(log.parent / f"{venue}.races.json", {number: post}, post)


def write_jravan(data: Path) -> None:
    """JRA-VAN on D1: T-12 as logged (agrees), T-8 with runner 2 priced 0.3 higher (an odds
    conflict), T-9 never logged (missed by the logger)."""
    post, _ = RUN_PLAN[JV_RACE]
    moved = {**run_prices(JV_RACE, 1), "2": round(run_prices(JV_RACE, 1)["2"] + 0.3, 1)}
    rows = (
        jravan_rows(JV_RACE, "WIN", post - timedelta(minutes=12), run_prices(JV_RACE, 0), post=post)
        + jravan_rows(JV_RACE, "WIN", post - timedelta(minutes=8), moved, post=post)
        + jravan_rows(JV_RACE, "WIN", post - timedelta(minutes=9), {"1": 9.9, "2": 9.9}, post=post)
    )
    target = data / "processed" / "jravan" / "odds_timeseries" / f"{D1.isoformat()}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), target)


def write_holdout_garbage(data: Path) -> str:
    held = HELD.isoformat()
    folder = data / "odds_snapshots" / "jra" / held
    folder.mkdir(parents=True)
    for name in ("TOK.jsonl.gz", "TOK.races.json"):
        (folder / name).write_bytes(GARBAGE)
    for source in ("jravan", "jra"):
        target = data / "processed" / source / "odds_timeseries" / f"{held}.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(GARBAGE)
    return held


def store(tmp_path: Path, monkeypatch) -> Path:
    data = tmp_path / "data"
    monkeypatch.setenv(DATA_VAR, str(data))
    assert not is_holdout_day("japan", D1) and not is_holdout_day("japan", D2)
    assert is_holdout_day("japan", HELD)
    for race_id, (post, boards) in RUN_PLAN.items():
        write_logs(data, race_id, post, boards)
    write_jravan(data)
    write_holdout_garbage(data)
    return data


def freeze() -> None:
    default_registry("japan").freeze_family(logger_lag.FAMILY_ID, logger_lag.family_spec())


def invoke(*args: str):
    from typer.testing import CliRunner

    from horsetrack.cli import app

    return CliRunner().invoke(app, ["japan", "logger-lag", "run", *args])


def run_entries(data: Path) -> list[dict]:
    path = data / "registry" / "japan.jsonl"
    if not path.is_file():
        return []
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    family = logger_lag.FAMILY_ID
    return [e for e in lines if e.get("kind") == "run" and e["record"]["family_id"] == family]


def repo_status() -> str:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=all"],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip


def test_a_run_writes_the_lag_the_identity_file_and_one_registry_record(tmp_path, monkeypatch):
    data = store(tmp_path, monkeypatch)
    freeze()
    before = repo_status()

    result = logger_lag.run()

    lag_file = Path(result["lag_file"])
    assert lag_file.resolve() == (data / "reports" / "logger-board-lag.json").resolve()
    lag = json.loads(lag_file.read_text(encoding="utf-8"))
    assert (lag["lag_s"], lag["post_close_min"]) == (RUN_LAG, RUN_POST_CLOSE)
    assert lag["days"] == ["2026-11-28", "2026-11-30"], "from the first day with fetch times"
    assert lag["family_id"] == logger_lag.FAMILY_ID
    entries = run_entries(data)
    assert len(entries) == 1 and entries[0]["record"]["status"] == "scored"
    assert lag["run_id"] == entries[0]["run_id"]
    assert snapshot.load_board_lag() == snapshot.BoardLag(RUN_LAG, RUN_POST_CLOSE)
    assert Path(result["report"]).is_file() and data in Path(result["report"]).resolve().parents

    identity = json.loads(Path(result["identity_file"]).read_text(encoding="utf-8"))
    assert data in Path(result["identity_file"]).resolve().parents
    post, _ = RUN_PLAN[JV_RACE]
    conflicts = [(c["source"], c["race_id"], c["pool"], ts(c["stamp_utc"]), tuple(c["causes"]))
                 for c in identity["conflicts"]]  # fmt: skip
    assert conflicts == [("jravan", JV_RACE, "WIN", ts(post - timedelta(minutes=8)), ("odds",))]
    missed = [
        (m["source"], m["race_id"], m["pool"], ts(m["stamp_utc"])) for m in identity["missed"]
    ]
    assert missed == [("jravan", JV_RACE, "WIN", ts(post - timedelta(minutes=9)))]
    assert repo_status() == before, "nothing is written inside the repository"


def test_a_run_without_a_logged_board_is_a_failed_registry_record(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setenv(DATA_VAR, str(data))
    post, boards = RUN_PLAN["jra:2026-11-28:TOK:01"]
    write_logs(data, "jra:2026-11-28:TOK:01", post, boards, stamped=False)  # final boards only
    freeze()
    result = invoke("--day", D1.isoformat())
    assert result.exit_code != 0
    entries = run_entries(data)
    assert len(entries) == 1 and entries[0]["record"]["status"] == "failed"
    assert not (data / "reports" / "logger-board-lag.json").exists()


@pytest.mark.parametrize("state", ["unfrozen", "frozen with another spec"])
def test_the_run_refuses_before_the_family_is_frozen(state, tmp_path, monkeypatch):
    data = store(tmp_path, monkeypatch)
    if state != "unfrozen":
        default_registry("japan").freeze_family(logger_lag.FAMILY_ID, {"not": "the spec"})
    with monkeypatch.context() as mp:
        opened = spy_opens(mp, data)
        result = invoke()
    assert result.exit_code != 0
    assert opened == [], "no log, sidecar or day file is read before the freeze"
    assert not (data / "reports" / "logger-board-lag.json").exists()
    assert run_entries(data) == []


def test_holdout_day_files_are_never_opened(tmp_path, monkeypatch):
    data = store(tmp_path, monkeypatch)
    held = HELD.isoformat()
    freeze()
    with monkeypatch.context() as mp:
        opened = spy_opens(mp, data, forbidden=held)
        result = invoke()
        assert [p for p in opened if held in p] == []
        assert result.exit_code == 0, (result.output, result.exception)
        lag = json.loads((data / "reports" / "logger-board-lag.json").read_text(encoding="utf-8"))
        assert held not in lag["days"]

        invoke("--day", held, "--day", D1.isoformat())  # asked for by name: still never opened
        assert [p for p in opened if held in p] == []
