"""Ticket #1067: the market-form mining frame (#811) at T-11 and T-6 is built from the runners
known then, not from the eventual starters (`research/market_form_run.py`).

Contract pinned here, through ``market_form_run.load_frame(*, end, rebuild)`` on a synthetic jravan
store (``runners`` and ``races`` under ``$HORSETRACK_DATA_DIR/processed/jravan``, written as
test_market_form.py writes it, scratched runners included with ``is_scratched`` and no final odds)
with the boards stubbed: ``projected_boards(files, *, lag, folds)`` keeps its contract and returns
(the runners priced on each race's T-k board with their projected Win price, race_id, horse_no,
checkpoint, odds_proj; the WIN dividends, race_id, horse_no, win_dividend; counts), and
``pfi.v2_day_files``, ``load_board_lag`` and ``load_folds`` are stubbed so no day file, lag file or
nowcast is read.

- A decision row at T-k is a runner of the race priced on its T-k board, or one that started (a
  starter missing from the board keeps its race's ln_q_proj null, as before). A runner scratched
  after T-k is a decision row at T-k: ``starter`` False, won false, ln_q_final and win_dividend
  NaN. A runner scratched before T-k (not on its board) is no row at T-k. ``starter`` (bool) is a
  column of the frame, True on every runner with a final Win price. A race none of whose runners
  has a result (on its boards, no result in the store yet) has no outcome and no row.
- ln_q_proj at T-k: ln of 1/odds_proj normalised over the race's decision rows at T-k.
  ln_q_final: ln of 1/win_odds normalised over the race's starters.
- A race day's features are those of its card as known that morning: a late scratch changes none
  of them (``weight_vs_standard_kg``'s standard included). The form history behind them is the
  starters' runs only: a race a horse was scratched from is no run of it, its jockey or its
  trainer. (``market_form.load_runs`` stays the starters, #811's test.)
- Incidence (private): the counts ``load_frame`` returns, and writes beside the cached frame under
  the data directory, carry per checkpoint k and race year y ``late_scratch_races_t{k}_{y}`` and
  ``late_scratch_runners_t{k}_{y}``: the races, and the runners, on the T-k field that did not
  start (a year or checkpoint without one may be absent or 0).

Every value is made up (D21); the race days are development days (checked).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.store.build import arrow_schema
from horsetrack.countries.japan.research import market_form, market_form_run

FEATURES = tuple(market_form.FEATURES)
END = date(2021, 12, 31)


# --------------------------------------------------------------------------- a synthetic store


@dataclass(frozen=True)
class Runner:
    no: int
    horse: str
    jockey: str
    trainer: str
    wt: float
    final: float | None  # final Win odds; None: scratched (no final odds, no result)
    pos: int | None
    t11: float | None = None  # projected Win price on the T-11 board; None: not on it
    t6: float | None = None


@dataclass(frozen=True)
class Race:
    race_id: str
    runners: tuple[Runner, ...]
    dividend: tuple[int, float] | None = None  # (winner's horse_no, WIN yen per 100)
    settled: bool = True  # False: no result in the store yet (no runner flagged scratched)

    @property
    def day(self) -> date:
        return date.fromisoformat(self.race_id.split(":")[1])


def _store_row(schema: pa.Schema, **values) -> dict:
    row = dict.fromkeys(schema.names)
    row.update(values)
    return row


def write_store(data: Path, races: list[Race]) -> None:
    race_rows, runner_rows = [], []
    for race in races:
        venue, race_no = race.race_id.split(":")[2], int(race.race_id.split(":")[3])
        common = dict(
            jurisdiction="jra", race_id=race.race_id, race_date=race.day, venue=venue,
            race_no=race_no,
        )  # fmt: skip
        race_rows.append(
            common | dict(race_class="allowance", surface="turf", distance_m=1600, status="result")
        )
        for r in race.runners:
            runner_rows.append(
                common
                | dict(
                    horse_id=r.horse, horse_no=r.no, jockey_code=r.jockey, trainer_code=r.trainer,
                    actual_wt_kg=r.wt, win_odds=r.final, finish_pos=r.pos,
                    is_scratched=r.final is None and race.settled,
                )
            )  # fmt: skip
    root = data / "processed" / "jravan"
    root.mkdir(parents=True)
    for name, rows in (("races", race_rows), ("runners", runner_rows)):
        schema = arrow_schema(name)
        table = pa.Table.from_pylist([_store_row(schema, **r) for r in rows], schema=schema)
        table = table.sort_by([("race_date", "ascending"), ("race_id", "ascending")])
        pq.write_table(table, root / f"{name}.parquet", row_group_size=4)


def boards(races: list[Race]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`projected_boards`' first two frames: the runners priced on each T-k board, and the WIN
    dividends."""
    proj, paid = [], []
    for race in races:
        for r in race.runners:
            for k, odds in ((11, r.t11), (6, r.t6)):
                if odds is not None:
                    proj.append((race.race_id, r.no, k, float(odds)))
        if race.dividend is not None:
            paid.append((race.race_id, race.dividend[0], float(race.dividend[1])))
    proj = pd.DataFrame(proj, columns=["race_id", "horse_no", "checkpoint", "odds_proj"])
    paid = pd.DataFrame(paid, columns=["race_id", "horse_no", "win_dividend"])
    return (
        proj.astype({"horse_no": "int64", "checkpoint": "int64"}),
        paid.astype({"horse_no": "int64"}),
    )


def build(root: Path, races: list[Race]) -> tuple[pd.DataFrame, dict, Path]:
    """`load_frame` through END on the store of `races` under `root`/data: (frame, counts, the
    data directory)."""
    days = sorted({race.day for race in races})
    assert not any(is_holdout_day("japan", d) for d in days), "premise: development days only"
    data = (root / "data").resolve()
    write_store(data, races)
    proj, paid = boards(races)

    def projected(files, **kwargs):
        return proj.copy(), paid.copy(), Counter(day_files=len(files))

    day_files = [root / "days" / f"{d.isoformat()}.parquet" for d in days]
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data))
        mp.setattr(market_form_run.pfi, "v2_day_files", lambda start: (list(day_files), 0))
        mp.setattr(market_form_run, "load_board_lag", lambda *a, **k: None)
        mp.setattr(market_form_run, "load_folds", lambda *a, **k: None)
        mp.setattr(market_form_run, "projected_boards", projected)
        frame, counts = market_form_run.load_frame(end=END, rebuild=True)
    return frame, counts, data


def rows_at(frame: pd.DataFrame, race_id: str, checkpoint: int) -> pd.DataFrame:
    at = (frame["race_id"].astype(str) == race_id) & (frame["checkpoint"].astype(int) == checkpoint)
    out = frame.loc[at.to_numpy()].set_index(frame.loc[at.to_numpy(), "horse_id"].astype(str))
    assert out.index.is_unique, (race_id, checkpoint)
    return out


def ln_shares(odds: dict) -> dict:
    """ln of 1/odds normalised over the runners given."""
    inverse = {h: 1.0 / o for h, o in odds.items()}
    total = sum(inverse.values())
    return {h: math.log(v / total) for h, v in inverse.items()}


# --------------------------------------------------------------------------- the races

HISTORY_RACE = "jra:2019-12-01:TOK:01"
DECISION_RACE = "jra:2020-02-02:TOK:01"
LATER_RACE = "jra:2020-02-09:TOK:01"
T11 = {1: 1.9, 2: 4.2, 3: 6.5, 4: 8.0, 5: 14.0}  # the decision race's projected T-11 board
T6 = {1: 1.85, 2: 4.4, 3: 6.2, 4: 8.5, 5: 14.5}
FINAL = {1: 1.8, 2: 4.5, 3: 6.0, 4: 9.0, 5: 15.0}
HORSE = {no: f"H{no}" for no in range(1, 7)}
CASES = ("starts", "scratched-after-t6", "scratched-after-t11", "never-listed")


def decision_race(case: str) -> Race:
    """The favourite H1 (J1, 57 kg) starts, scratches after T-6, scratches between T-11 and T-6,
    or is never listed; H6 is scratched before T-11 in every case. The card's standard weight is
    57 kg with H1 on it (57, 57, 55, 55, 56, 54: a tie goes to the heavier) and 55 kg without."""
    scratched = case.startswith("scratched")
    fav = Runner(
        1, "H1", "J1", "T1", 57.0, None if scratched else FINAL[1], None if scratched else 2,
        t11=T11[1], t6=None if case == "scratched-after-t11" else T6[1],
    )  # fmt: skip
    rest = (
        Runner(2, "H2", "J2", "T2", 57.0, FINAL[2], 3, t11=T11[2], t6=T6[2]),
        Runner(3, "H3", "J3", "T1", 55.0, FINAL[3], 1, t11=T11[3], t6=T6[3]),
        Runner(4, "H4", "J4", "T3", 55.0, FINAL[4], 4, t11=T11[4], t6=T6[4]),
        Runner(5, "H5", "J5", "T2", 56.0, FINAL[5], 5, t11=T11[5], t6=T6[5]),
        Runner(6, "H6", "J6", "T3", 54.0, None, None),  # scratched before T-11: on no board
    )
    field = rest if case == "never-listed" else (fav, *rest)
    return Race(DECISION_RACE, field, dividend=(3, 600.0))


def world(case: str) -> list[Race]:
    """H1's run before (2019-12-01, ridden by J9), the decision race, and a race a week later
    where H1 runs for J1 and J1, J2, J3, T1 and T2 ride and train again."""
    history = Race(
        HISTORY_RACE,
        (
            Runner(1, "H1", "J9", "T1", 57.0, 2.0, 2),
            Runner(2, "H7", "J1", "T1", 57.0, 3.0, 1),
            Runner(3, "H8", "J2", "T2", 56.0, 5.0, 3),
        ),
        dividend=(2, 300.0),
    )
    later = Race(
        LATER_RACE,
        (
            Runner(1, "H1", "J1", "T1", 57.0, 3.0, 2, t11=3.1, t6=3.0),
            Runner(2, "H7", "J2", "T1", 57.0, 2.5, 1, t11=2.4, t6=2.5),
            Runner(3, "H8", "J3", "T2", 57.0, 4.0, 3, t11=4.2, t6=4.1),
        ),
        dividend=(2, 250.0),
    )
    return [history, decision_race(case), later]


@pytest.fixture(scope="module")
def frames(tmp_path_factory) -> dict[str, pd.DataFrame]:
    out = {}
    for case in CASES:
        frame, _, _ = build(tmp_path_factory.mktemp(f"t1067-{case}"), world(case))
        out[case] = frame
    return out


# --------------------------------------------------------------------------- the T-k board


@pytest.mark.parametrize("case", ["scratched-after-t6", "scratched-after-t11"])
def test_a_later_scratch_does_not_change_the_t11_board(case, frames):
    """The favourite scratches after T-11: it stays among the race's T-11 decision rows, every
    T-11 share is its share of the whole T-11 board, and every T-11 value is what it is when the
    favourite starts; it is not a starter, has no final chance, no win and no dividend. At T-6 it
    is a decision row only while it is still on the T-6 board. Its scratched race is no run in
    anyone's form history."""
    got, starts, never = frames[case], frames["starts"], frames["never-listed"]
    t11, base = rows_at(got, DECISION_RACE, 11), rows_at(starts, DECISION_RACE, 11)
    assert set(t11.index) == {"H1", "H2", "H3", "H4", "H5"}, "the T-11 field, the scratch included"
    assert set(base.index) == set(t11.index)
    want = ln_shares(T11)
    for no in T11:
        horse = HORSE[no]
        assert float(t11.loc[horse, "ln_q_proj"]) == pytest.approx(want[no], abs=1e-9), horse
        assert float(t11.loc[horse, "ln_q_proj"]) == pytest.approx(
            float(base.loc[horse, "ln_q_proj"]), abs=1e-12
        ), horse
    np.testing.assert_array_equal(
        t11.loc[sorted(t11.index), list(FEATURES)].to_numpy(dtype=float),
        base.loc[sorted(t11.index), list(FEATURES)].to_numpy(dtype=float),
        err_msg="a late scratch moved a T-11 feature",
    )
    for column in ("race_date", "meeting_id", "era_pre_reform"):
        assert list(t11.loc[sorted(t11.index), column]) == list(
            base.loc[sorted(t11.index), column]
        ), column

    assert "starter" in got.columns and got["starter"].dtype == bool
    fav = t11.loc["H1"]
    assert not bool(fav["starter"]) and not bool(fav["won"])
    assert math.isnan(float(fav["ln_q_final"])) and math.isnan(float(fav["win_dividend"]))
    final = ln_shares({no: FINAL[no] for no in (2, 3, 4, 5)})
    for no in (2, 3, 4, 5):
        row = t11.loc[HORSE[no]]
        assert bool(row["starter"]), no
        assert bool(row["won"]) is (no == 3), no
        assert float(row["ln_q_final"]) == pytest.approx(final[no], abs=1e-9), no
    assert float(t11.loc["H3", "win_dividend"]) == pytest.approx(600.0)

    t6 = rows_at(got, DECISION_RACE, 6)
    field = dict(T6) if case == "scratched-after-t6" else {n: o for n, o in T6.items() if n != 1}
    assert set(t6.index) == {HORSE[n] for n in field}, "the T-6 field as known at T-6"
    want6 = ln_shares(field)
    for no in field:
        assert float(t6.loc[HORSE[no], "ln_q_proj"]) == pytest.approx(want6[no], abs=1e-9), no
    if 1 in field:
        assert not bool(t6.loc["H1", "starter"])

    # premise: the eventual starters' board is another board
    assert abs(float(rows_at(never, DECISION_RACE, 11).loc["H2", "ln_q_proj"]) - want[2]) > 0.05

    # the form history is the starters' runs: a week later, when H1 runs for J1, its jockey
    # change and every form value are those of a world where it was never entered in the race it
    # was scratched from, not those of one where it ran
    for cp in (11, 6):
        later, unlisted = rows_at(got, LATER_RACE, cp), rows_at(never, LATER_RACE, cp)
        assert set(later.index) == set(unlisted.index) == {"H1", "H7", "H8"}, cp
        np.testing.assert_array_equal(
            later.loc[sorted(later.index), list(FEATURES)].to_numpy(dtype=float),
            unlisted.loc[sorted(later.index), list(FEATURES)].to_numpy(dtype=float),
            err_msg=f"T-{cp}: a scratched runner's race entered the form history",
        )
    # premise: had H1 run, the run would count (its jockey unchanged after a run with J1)
    assert float(rows_at(starts, LATER_RACE, 11).loc["H1", "jockey_changed"]) == 0.0
    assert float(rows_at(never, LATER_RACE, 11).loc["H1", "jockey_changed"]) == 1.0


# --------------------------------------------------------------------------- incidence


def _race(race_id: str, field, winner: int, dividend: float) -> Race:
    """A race of (horse_no, final odds or None, T-11 odds or None, T-6 odds or None) runners, each
    its own horse and jockey; a runner with final odds finishes in field order."""
    tag = race_id.replace(":", "-")
    runners, pos = [], 0
    for no, final, t11, t6 in field:
        pos += final is not None
        runners.append(
            Runner(
                no, f"{tag}-X{no}", f"{tag}-J{no}", "T1", 56.0, final,
                None if final is None else (1 if no == winner else pos + 1), t11=t11, t6=t6,
            )
        )  # fmt: skip
    return Race(race_id, tuple(runners), dividend=(winner, dividend))


INCIDENCE = [
    # 2020: one race whose runner 1 scratches between T-11 and T-6, one where 5 and 6 scratch
    # after T-6, one with only a scratch before T-11; 2021: one late scratch after T-6, one none
    _race("jra:2020-03-01:NAK:01", [
        (1, None, 2.0, None), (2, 3.0, 3.2, 3.1), (3, 5.0, 5.5, 5.2), (4, 8.0, 7.0, 7.5),
        (5, 12.0, 11.0, 11.5),
    ], winner=2, dividend=300.0),
    _race("jra:2020-03-01:NAK:02", [
        (1, 2.5, 2.4, 2.5), (2, 4.0, 4.2, 4.1), (3, 6.0, 6.2, 6.1), (4, 9.0, 8.8, 8.9),
        (5, None, 10.0, 10.5), (6, None, 20.0, 21.0),
    ], winner=1, dividend=250.0),
    _race("jra:2020-03-01:NAK:03", [
        (1, 2.2, 2.3, 2.2), (2, 3.5, 3.4, 3.5), (3, 7.0, 6.8, 7.1), (4, 10.0, 9.5, 9.8),
        (5, 14.0, 15.0, 14.5), (6, None, None, None),
    ], winner=2, dividend=350.0),
    _race("jra:2021-03-07:NAK:01", [
        (1, 1.9, 2.0, 1.9), (2, None, 3.6, 3.5), (3, 6.5, 6.0, 6.3), (4, 9.5, 9.0, 9.2),
        (5, 16.0, 15.0, 15.5),
    ], winner=1, dividend=190.0),
    _race("jra:2021-03-07:NAK:02", [
        (1, 2.8, 2.9, 2.8), (2, 3.3, 3.2, 3.3), (3, 5.0, 5.2, 5.1), (4, 11.0, 10.0, 10.5),
    ], winner=2, dividend=330.0),
]  # fmt: skip
INCIDENCE_COUNTS = {
    # (checkpoint, year): (races, runners) where a runner on the T-k field did not start
    (11, 2020): (2, 3),
    (6, 2020): (1, 2),
    (11, 2021): (1, 1),
    (6, 2021): (1, 1),
}


def test_late_scratches_are_counted_privately_by_year_and_checkpoint(tmp_path):
    """The races and runners where a scratch after T-k changed the T-k field, per checkpoint and
    year, in load_frame's counts and the counts file beside the cached frame (under the data
    directory); a scratch before T-11 is not one."""
    frame, counts, data = build(tmp_path, INCIDENCE)
    for (cp, year), (races, runners) in INCIDENCE_COUNTS.items():
        assert counts.get(f"late_scratch_races_t{cp}_{year}", 0) == races, (cp, year, counts)
        assert counts.get(f"late_scratch_runners_t{cp}_{year}", 0) == runners, (cp, year)

    # the frame's decision rows agree with the counts
    late = frame.loc[~frame["starter"].to_numpy(dtype=bool)]
    years = pd.to_datetime(late["race_date"]).dt.year.to_numpy()
    for (cp, year), (races, runners) in INCIDENCE_COUNTS.items():
        at = (late["checkpoint"].astype(int).to_numpy() == cp) & (years == year)
        assert int(at.sum()) == runners and late.loc[at, "race_id"].nunique() == races, (cp, year)
    assert "jra:2020-03-01:NAK:03" not in set(late["race_id"]), "a scratch before T-11"

    # private: written beside the cached frame under the data directory
    written = sorted((data / "features" / "japan" / "market_form").glob("*.json"))
    assert len(written) == 1
    stored = json.loads(written[0].read_text(encoding="utf-8"))
    for (cp, year), (races, runners) in INCIDENCE_COUNTS.items():
        assert stored.get(f"late_scratch_races_t{cp}_{year}", 0) == races, (cp, year)
        assert stored.get(f"late_scratch_runners_t{cp}_{year}", 0) == runners, (cp, year)


# --------------------------------------------------------------------------- no result yet


def _unsettled(race_id: str, board) -> Race:
    """A race of (horse_no, T-11 odds, T-6 odds) runners, each on its boards, whose result is not
    in the store yet: no final odds, no finish, no scratch flag and no WIN dividend."""
    tag = race_id.replace(":", "-")
    runners = tuple(
        Runner(no, f"{tag}-X{no}", f"{tag}-J{no}", "T1", 56.0, None, None, t11=t11, t6=t6)
        for no, t11, t6 in board
    )
    return Race(race_id, runners, settled=False)


# runner 1 of the settled race scratches after T-6: it is on both boards
SETTLED = _race(
    "jra:2020-03-01:NAK:01",
    [(1, None, 2.0, 2.1), (2, 3.0, 3.2, 3.1), (3, 5.0, 5.5, 5.2), (4, 8.0, 7.0, 7.5)],
    winner=2,
    dividend=300.0,
)
UNSETTLED = [
    # a later race of the settled race's day, and a race day of its own, logged before results
    _unsettled("jra:2020-03-01:NAK:02", [(1, 2.6, 2.5), (2, 3.9, 4.0), (3, 6.4, 6.2)]),
    _unsettled("jra:2021-03-07:NAK:01", [(1, 1.8, 1.9), (2, 4.4, 4.3), (3, 7.5, 7.2)]),
]


def test_a_race_with_no_result_yet_has_no_rows(tmp_path):
    """A race whose runners are priced on its T-k boards but none of which has a result (its day
    logged before the results reach the store) has no outcome: no row at any checkpoint, and no
    late scratch in the counts. The settled race beside it keeps its whole T-k field, its runner
    scratched after T-6 a row with starter False."""
    frame, counts, _ = build(tmp_path, [SETTLED, *UNSETTLED])

    horses = {r.no: r.horse for r in SETTLED.runners}
    for cp in (11, 6):
        got = rows_at(frame, SETTLED.race_id, cp)
        assert set(got.index) == set(horses.values()), f"T-{cp}: the late scratch is a row"
        late = got.loc[horses[1]]
        assert not bool(late["starter"]) and not bool(late["won"]), cp
        assert math.isnan(float(late["ln_q_final"])), cp
        want = ln_shares({r.no: getattr(r, f"t{cp}") for r in SETTLED.runners})
        for no, horse in horses.items():
            assert float(got.loc[horse, "ln_q_proj"]) == pytest.approx(want[no], abs=1e-9), cp

    for race in UNSETTLED:
        assert race.race_id not in set(frame["race_id"].astype(str)), race.race_id

    # the incidence is the settled race's one late scratch at each checkpoint
    for cp in (11, 6):
        assert counts.get(f"late_scratch_races_t{cp}_2020", 0) == 1, (cp, counts)
        assert counts.get(f"late_scratch_runners_t{cp}_2020", 0) == 1, (cp, counts)
        assert counts.get(f"late_scratch_races_t{cp}_2021", 0) == 0, (cp, counts)
        assert counts.get(f"late_scratch_runners_t{cp}_2021", 0) == 0, (cp, counts)
