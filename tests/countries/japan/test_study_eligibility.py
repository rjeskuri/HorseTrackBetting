"""The missing-value studies' race eligibility, kept as the owner decided it (#1292, 2026-12-07).

The owner's rule (feature-spec 1.2; `missing_values_run.DATA_RULES["rows"]`, unchanged so wave 1's
frozen spec keeps its hash): a runner is a row when it holds a Win share at the decision; a race is
dropped when
- (a) "under_two_prices": fewer than two of its runners hold a share at the decision (none at all
  included), whatever the result; checked first;
- (b) "winner_unpriced": two or more runners hold a share and no winner is among them (outcome
  dependent, kept knowingly).

Contract pinned here (`horsetrack.countries.japan.studies.missing_values_run`):

- `drop_ineligible(frame, share) -> (kept, dropped)`: `frame` has one row per runner with
  race_id, race_date (datetime64), `won` (bool) and the `share` column (non-finite: no price at
  the decision). `kept` holds the rows of the kept races that hold a share, every column
  unchanged. `dropped` holds one row per dropped race: race_id, quarter ("YYYYQn" of race_date)
  and reason ("under_two_prices" or "winner_unpriced"), so later studies (#1294) can use them.
- `load_frame(spec, counts)`: the store read applies that rule; `counts` still reports the totals
  under "races_under_two_shares" (a) and "races_without_winner" (b).
- Every study report (`run_study` of wave 1, wave 2 and the T-3 study) carries a section whose
  heading names the dropped races, with a table of the count per quarter for (a) and (b)
  separately (one row per quarter and reason, or one row per quarter with a column per reason).

Expected values come from the hand-built races below; never from the module under test.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import re
from collections import Counter
from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.features.store import store_dir
from horsetrack.countries.japan.frame.spec import frame_dir
from horsetrack.countries.japan.studies import missing_values as ms
from horsetrack.countries.japan.studies import missing_values_run as run
from horsetrack.countries.japan.studies import missing_values_t3 as t3
from horsetrack.countries.japan.studies import missing_values_wave2 as w2

from missing_values_synth import make_world

A, B = "under_two_prices", "winner_unpriced"
NAN, INF = float("nan"), float("inf")
BOOT = {"n_boot": 100, "level": 0.95, "seed": 5}
ALPHA_MENU = ["fold_mean", "median", "native_nan"]
BETA_MENU = ["fold_mean", "median", "race_mean", "native_nan"]
DECLARED = {"alpha": "median", "beta": "native_nan"}


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))


def _registry(path) -> Registry:
    return Registry(path / "registry.jsonl", holdout_log=path / "holdout.jsonl")


# ---------------------------------------------------------------------------------------------
# The pure rule
# ---------------------------------------------------------------------------------------------

# (race_id, race_date, [(horse_id, ln share, won), ...])
RACES = [
    # kept: three priced runners, the winner among them
    ("K1", "2015-01-10", [("h1", -0.5, True), ("h2", -1.0, False), ("h3", -2.0, False)]),
    # kept: an unpriced loser (NaN) and a -inf share leave the row, not the race
    (
        "K2",
        "2015-04-11",
        [("h1", -0.7, False), ("h2", -0.9, True), ("h3", NAN, False), ("h4", -INF, False)],
    ),
    # kept: a dead heat with one winner priced and one not: a winner is among the priced runners
    ("K3", "2015-10-03", [("h1", -0.6, True), ("h2", -1.1, False), ("h3", NAN, True)]),
    # (a): one priced runner, and it won
    ("A1", "2015-02-07", [("h1", -0.1, True), ("h2", NAN, False), ("h3", NAN, False)]),
    # (a): no runner priced at all
    ("A0", "2015-11-07", [("h1", NAN, True), ("h2", NAN, False), ("h3", NAN, False)]),
    # (a) before (b): one priced runner, the winner unpriced
    ("A2", "2015-02-14", [("h1", -0.2, False), ("h2", NAN, True)]),
    # (b): two priced runners, the winner unpriced
    ("B1", "2015-05-09", [("h1", -0.3, False), ("h2", -0.8, False), ("h3", NAN, True)]),
    # (b): three priced runners, the winner unpriced
    (
        "B2",
        "2015-11-14",
        [("h1", -0.3, False), ("h2", -0.8, False), ("h3", -1.5, False), ("h4", NAN, True)],
    ),
]
DROPPED = {
    "A1": ("2015Q1", A),
    "A0": ("2015Q4", A),
    "A2": ("2015Q1", A),
    "B1": ("2015Q2", B),
    "B2": ("2015Q4", B),
}


def _runners(races=RACES) -> pd.DataFrame:
    rows = [
        {
            "race_id": race,
            "horse_id": horse,
            "race_date": pd.Timestamp(day),
            "won": won,
            "ln_share": share,
            "venue": "05",
        }
        for race, day, runners in races
        for horse, share, won in runners
    ]
    return pd.DataFrame(rows)


def _sorted(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(["race_id", "horse_id"]).reset_index(drop=True)


def test_each_kind_of_ineligible_race_is_dropped_under_its_reason_with_its_quarter():
    _kept, dropped = run.drop_ineligible(_runners(), "ln_share")
    got = {
        r["race_id"]: (r["quarter"], r["reason"])
        for r in dropped[["race_id", "quarter", "reason"]].to_dict("records")
    }
    assert got == DROPPED
    assert len(dropped) == len(DROPPED)  # one row per dropped race, not per runner


def test_a_kept_race_keeps_its_priced_rows_unchanged():
    frame = _runners()
    kept, _dropped = run.drop_ineligible(frame, "ln_share")
    assert set(kept["race_id"]) == {"K1", "K2", "K3"}
    want = frame[frame["race_id"].isin(["K1", "K2", "K3"]) & np.isfinite(frame["ln_share"])]
    pd.testing.assert_frame_equal(
        _sorted(kept[list(frame.columns)]), _sorted(want), check_dtype=False
    )


@pytest.mark.parametrize(
    "race, reason",
    [
        pytest.param(r, DROPPED.get(r[0], (None, None))[1], id=r[0])
        for r in RACES
        if r[0] in {"K1", "A1", "A0", "B1"}
    ],
)
def test_one_race_alone_is_kept_or_dropped_under_its_reason(race, reason):
    kept, dropped = run.drop_ineligible(_runners([race]), "ln_share")
    if reason is None:
        assert dropped.empty
        assert set(kept["race_id"]) == {race[0]}
    else:
        assert kept.empty
        assert list(dropped["reason"]) == [reason]


def test_the_dropped_counts_per_quarter_follow_each_race_s_date():
    # The same races moved one quarter later each: the quarters move with them.
    shifted = [
        (race, str((pd.Timestamp(day) + pd.DateOffset(months=3)).date()), runners)
        for race, day, runners in RACES
    ]
    _kept, dropped = run.drop_ineligible(_runners(shifted), "ln_share")
    counts = Counter(zip(dropped["quarter"], dropped["reason"], strict=True))
    assert counts == Counter(
        {("2015Q2", A): 2, ("2015Q3", B): 1, ("2016Q1", A): 1, ("2016Q1", B): 1}
    )


# ---------------------------------------------------------------------------------------------
# The store read and the reports
# ---------------------------------------------------------------------------------------------

# The planted dropped races added to the store, one per kind and two quarters each, one in an
# earlier year file: (race_id, day, [(ln share, won)]).
STORE_DROPS = [
    ("X-A1", date(2015, 2, 7), [(-0.1, True), (NAN, False), (NAN, False)]),  # (a) one priced
    ("X-A0", date(2015, 11, 7), [(NAN, True), (NAN, False), (NAN, False)]),  # (a) none priced
    ("X-A2", date(2014, 3, 1), [(-0.2, False), (NAN, True)]),  # (a) before (b)
    ("X-B1", date(2015, 5, 9), [(-0.3, False), (-0.8, False), (NAN, True)]),  # (b)
    ("X-B2", date(2015, 11, 14), [(-0.3, False), (-0.8, False), (-1.5, False), (NAN, True)]),
]
STORE_PER_QUARTER = {
    ("2014Q1", A): 1,
    ("2015Q1", A): 1,
    ("2015Q2", B): 1,
    ("2015Q4", A): 1,
    ("2015Q4", B): 1,
}
STORE_DROPPED_RACES = {race for race, _, _ in STORE_DROPS}


@pytest.fixture(scope="module")
def world():
    return make_world(1292, start=date(2015, 1, 1), end=date(2015, 12, 31))


def _store_rows(world: pd.DataFrame) -> pd.DataFrame:
    """Runner rows (race_id, horse_id, race_date as a date, venue, won, ln_share, a1, a2, b1):
    the synthetic world, every race priced with a winner, plus the planted dropped races."""
    w = world.reset_index(drop=True)
    rows = pd.DataFrame(
        {
            "race_id": w["race_id"],
            "horse_id": "h" + w.groupby("race_id").cumcount().astype(str),
            "race_date": [d.date() for d in w["race_date"]],
            "venue": w["meeting_id"].str.split("-").str[-1],
            "won": w["won"].astype(bool),
            "ln_share": np.log(w["q"].to_numpy(dtype=float)),
            "a1": w["a1"],
            "a2": w["a2"],
            "b1": w["b1"],
        }
    )
    extra = pd.DataFrame(
        [
            {
                "race_id": race,
                "horse_id": f"h{i}",
                "race_date": day,
                "venue": "0",
                "won": won,
                "ln_share": share,
                "a1": 0.1 * i,
                "a2": NAN,
                "b1": 0.2,
            }
            for race, day, runners in STORE_DROPS
            for i, (share, won) in enumerate(runners)
        ]
    )
    return pd.concat([rows, extra], ignore_index=True)


def _write_store(rows: pd.DataFrame, decision: str) -> None:
    """Every year from 2003 to 2015: the market file (the Win share at `decision`), the alpha
    (a1, a2) and beta (b1) concept files and the frame's runs (finish_pos 1 for a winner)."""
    q_col = f"win_ln_share_t{decision.removeprefix('T-')}"
    years = pd.Series([d.year for d in rows["race_date"]], index=rows.index)
    for year in range(run.FIRST_YEAR, 2016):
        part = rows[years == year]
        keys = {
            "race_id": part["race_id"].astype(str).tolist(),
            "horse_id": part["horse_id"].astype(str).tolist(),
            "race_date": part["race_date"].tolist(),  # every store file carries the day
        }
        files = {
            store_dir() / "market": {**keys, q_col: part["ln_share"].astype(float).tolist()},
            store_dir() / "alpha": {
                **keys,
                "a1": part["a1"].astype(float).tolist(),
                "a2": part["a2"].astype(float).tolist(),
            },
            store_dir() / "beta": {**keys, "b1": part["b1"].astype(float).tolist()},
        }
        for folder, columns in files.items():
            out = folder / decision / f"{year}.parquet"
            out.parent.mkdir(parents=True, exist_ok=True)
            _to_parquet(columns, out)
        runs = {
            **keys,
            "race_date": part["race_date"].tolist(),
            "venue": part["venue"].astype(str).tolist(),
            "finish_pos": np.where(part["won"].to_numpy(dtype=bool), 1, 2).astype("int64").tolist(),
        }
        out = frame_dir() / "long" / "runs" / f"{year}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        _to_parquet(runs, out)


def _to_parquet(columns: dict, out) -> None:
    arrays = {}
    for name, values in columns.items():
        if name == "race_date":
            arrays[name] = pa.array(values, pa.date32())
        elif name in ("race_id", "horse_id", "venue"):
            arrays[name] = pa.array(values, pa.string())
        elif name == "finish_pos":
            arrays[name] = pa.array(values, pa.int64())
        else:
            arrays[name] = pa.array(values, pa.float64())
    pq.write_table(pa.table(arrays), out)


def _wave_one_spec(decision: str = "T-10", quarters=("2015Q4",)) -> dict:
    return ms.build_spec(
        families={"alpha": ["a1", "a2"]},
        menu={"alpha": ALPHA_MENU},
        neutral={},
        quarters=list(quarters),
        decision=decision,
        penalty_grid=[0.1, 100.0],
        inner_splits=2,
        embargo_days=7,
        bootstrap=BOOT,
    )


def _wave_two_spec(decision: str = "T-10", fill: str = "fold_mean") -> dict:
    return w2.build_spec(
        fixed={"alpha": {"columns": ["a1", "a2"], "fill": fill}},
        families={"beta": ["b1"]},
        menu={"beta": BETA_MENU},
        neutral={},
        quarters=["2015Q4"],
        decision=decision,
        penalty_grid=[0.1, 100.0],
        inner_splits=2,
        embargo_days=7,
        bootstrap=BOOT,
    )


_HEADING = re.compile(r"^#{1,6}\s")


def _tables(lines: list[str]) -> list[list[dict]]:
    """The markdown tables in `lines`, each as a list of row dicts."""
    tables, block = [], []
    for line in [*lines, ""]:
        if line.startswith("|"):
            block.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif block:
            head, body = block[0], block[2:]
            tables.append([dict(zip(head, r, strict=False)) for r in body])
            block = []
    return tables


def _dropped_per_quarter(text: str) -> dict[tuple[str, str], int]:
    """(quarter, reason) -> races, from the first table holding quarters in a section whose
    heading names the dropped races; long (a reason column, a count column or one row per race)
    or wide (a column per reason) layouts both read."""
    lines = text.splitlines()
    starts = [
        i for i, line in enumerate(lines) if _HEADING.match(line) and "dropped" in line.lower()
    ]
    assert starts, "no report section names the dropped races"
    start = starts[0] + 1
    end = next((i for i in range(start, len(lines)) if _HEADING.match(lines[i])), len(lines))
    for table in _tables(lines[start:end]):
        if not table or "quarter" not in table[0]:
            continue
        out: Counter = Counter()
        head = list(table[0])
        if "reason" in head:
            count = [c for c in head if c not in ("quarter", "reason", "race_id")]
            for row in table:
                n = int(row[count[0]]) if count and "race_id" not in head else 1
                out[(row["quarter"], row["reason"])] += n
        elif A in head or B in head:
            for row in table:
                for reason in (A, B):
                    if reason in row and row[reason] not in ("", "None", "_none_"):
                        out[(row["quarter"], reason)] += int(float(row[reason]))
        else:
            continue
        return {k: v for k, v in out.items() if v}
    raise AssertionError("the dropped-races section has no per-quarter table by reason")


@pytest.fixture
def store(world):
    rows = _store_rows(world)
    _write_store(rows, "T-10")
    return rows


def test_load_frame_drops_the_planted_races_and_counts_each_reason(store, world):
    counts: dict = {}
    frame = run.load_frame(_wave_one_spec(), counts)
    assert counts["races_under_two_shares"] == 3  # the race with no price at all included
    assert counts["races_without_winner"] == 2
    assert not set(frame["race_id"]) & STORE_DROPPED_RACES
    assert counts["model_races"] == world["race_id"].nunique()
    assert len(frame) == len(world)


def test_the_wave_one_report_lists_the_dropped_races_per_quarter_and_reason(store, tmp_path):
    outcome = run.run_study(
        out_dir=tmp_path / "reports", registry=_registry(tmp_path), spec=_wave_one_spec()
    )
    assert _dropped_per_quarter(outcome.report_path.read_text("utf-8")) == STORE_PER_QUARTER


def test_the_wave_two_report_lists_the_dropped_races_per_quarter_and_reason(store, tmp_path):
    outcome = w2.run_study(
        out_dir=tmp_path / "reports", registry=_registry(tmp_path), spec=_wave_two_spec()
    )
    assert _dropped_per_quarter(outcome.report_path.read_text("utf-8")) == STORE_PER_QUARTER


def test_the_t3_report_lists_the_dropped_races_per_quarter_and_reason(world, tmp_path):
    _write_store(_store_rows(world), "T-3")
    identity = {"hypothesis_id": t3.HYPOTHESIS_ID, "ticket": t3.TICKET, "scope": t3.SCOPE}
    one = _wave_one_spec("T-3") | identity | {"family_id": t3.WAVE_ONE_ID}
    two = _wave_two_spec("T-3", DECLARED["alpha"]) | identity | {"family_id": t3.WAVE_TWO_ID}

    def compare(family, columns):
        before = pd.DataFrame({"race_id": ["r1"], "horse_id": ["h1"], columns[0]: [1.0]})
        after = before.assign(**{columns[0]: [2.0 if family == "alpha" else 1.0]})
        return t3.store_difference(before, after, [columns[0]])

    outcome = t3.run_study(
        out_dir=tmp_path / "reports",
        registry=_registry(tmp_path),
        specs=(one, two),
        compare=compare,
        declared=dict(DECLARED),
    )
    assert outcome.scope == {"alpha": True, "beta": False}
    assert _dropped_per_quarter(outcome.report_path.read_text("utf-8")) == STORE_PER_QUARTER
