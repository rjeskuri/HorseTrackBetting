"""Ticket #1214: the in-house speed figure (docs/feature-spec.md 2.2), `features.speed_figure`.

Contract pinned here (the coder follows it):

- `FAMILY == "japan-speed-figure-v1"`; `SPEC` is the method as plain JSON (a dict that json
  round-trips to an equal dict), which the validation freezes with `freeze_family(FAMILY, SPEC)`.
- `figures(runs, *, spec=SPEC)` takes rows in the frame's `runs.SCHEMA` columns and returns one
  row per input run, in input order: `horse_id`, `race_id`, `race_date`, `figure` (float, higher
  is faster: seconds per 1000 m faster than the run's adjusted par; NaN when not computable,
  never filled) and `figure_avail_utc` (the run's own `avail_utc`).
- The par of a cell (jurisdiction, venue, surface, distance_m) comes only from races strictly
  before the run's day, exponentially decayed by days (no hard window); a going adjustment and a
  pace adjustment (the race's early fraction, winner's time minus winner's last-3F, against its
  own par; none without a last-3F) are learned from earlier races; the run's own day's other
  results may be used (all published by the run's avail_utc).

The history is noise-free and synthetic: one race of six runners a day per cell for 120 days,
places 0.1 s/km apart; on odd days every turf race is HEAVY (1.5 s/km slower, all of it in the
last 3F, so the early fraction is unchanged) and the KYO dirt 1800 m race runs slow-early (early
fraction 3.6 s slower, finish 1.8 s slower). Test days D1 (good, normal pace), D2 (heavy turf,
slow-early KYO dirt) and D3 follow. Expected values come from that construction, never from the
code under test.

Fixture assumption the SPEC must meet: 120 earlier days with one race of six timed runners a day
in a cell clear the minimum effective weight for a par (whatever half-life the SPEC names).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from horsetrack.countries.japan.frame.blocks.runs import SCHEMA as RUNS_SCHEMA

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.features import speed_figure as sf

# isort: split
# (its own block: the sibling helper module)
from form_synth import known_from, table

DAY0 = date(2021, 1, 4)
HISTORY_DAYS = 120
D1, D2, D3 = (DAY0 + timedelta(days=HISTORY_DAYS + i) for i in range(3))
RUNNERS = 6
SPREAD = 0.1  # s/km between consecutive places
GOING = 1.5  # s/km slower on a HEAVY turf day
PACE_DELTA = 3.6  # s: the early fraction of a slow-early race
BETA = 0.5  # the share of that delay still in the finish time
SHIFT_DAY = 60  # the decay cell is 1 s/km faster from this history day on
TOL = 0.1  # s/km


@dataclass(frozen=True)
class Cell:
    no: int
    jurisdiction: str
    venue: str
    race_no: int
    surface: str
    distance: int
    pace: float  # s/km of the winner on a good, normal-pace day
    last3f: float | None  # the winner's last 3F (None: NAR, none published)

    @property
    def km(self) -> float:
        return self.distance / 1000


CELLS = {
    "tok_t1200": Cell(1, "jra", "TOK", 1, "turf", 1200, 58.5, 34.0),
    "tok_t1600": Cell(2, "jra", "TOK", 2, "turf", 1600, 59.5, 34.0),
    "tok_t2000": Cell(3, "jra", "TOK", 3, "turf", 2000, 61.0, 34.5),
    "kyo_t1200": Cell(4, "jra", "KYO", 1, "turf", 1200, 59.5, 34.0),
    "tok_d1600": Cell(5, "jra", "TOK", 4, "dirt", 1600, 62.0, 37.0),
    "kyo_d1800": Cell(6, "jra", "KYO", 2, "dirt", 1800, 63.0, 37.5),
    "nar44_d1200": Cell(7, "nar", "44", 1, "dirt", 1200, 64.0, None),
    "nar45_d1200": Cell(8, "nar", "45", 1, "dirt", 1200, 66.0, None),
    "nar45_d1400": Cell(9, "nar", "45", 2, "dirt", 1400, 64.0, None),
    "tok_j3000": Cell(10, "jra", "TOK", 5, "jump", 3000, 70.0, 40.0),
}
PACE_CELL = CELLS["kyo_d1800"]
DECAY_CELL = CELLS["nar45_d1400"]  # 65.0 s/km before SHIFT_DAY, 64.0 after
FLAT = [n for n, c in CELLS.items() if c.surface != "jump" and c is not DECAY_CELL]
TURF = [n for n, c in CELLS.items() if c.surface == "turf"]


def heavy(cell: Cell, index: int) -> bool:
    return cell.surface == "turf" and index % 2 == 1


def slow(cell: Cell, index: int) -> bool:
    return cell is PACE_CELL and index % 2 == 1


def winner_time(cell: Cell, index: int) -> float:
    pace = 65.0 if cell is DECAY_CELL and index < SHIFT_DAY else cell.pace
    t = pace * cell.km
    if heavy(cell, index):
        t += GOING * cell.km
    if slow(cell, index):
        t += BETA * PACE_DELTA
    return t


def race_rows(
    cell: Cell,
    index: int,
    times: list[float | None],
    *,
    race_no: int | None = None,
    scratched: frozenset[int] = frozenset(),
    surface: str | None = None,
    venue: str | None = None,
    distance: int | None = None,
    tag: str = "0",
) -> list[dict]:
    """One race of `cell` on day `index` (0 = DAY0), its runners' times as given (None: untimed;
    the indices in `scratched` are scratched). Finish positions rank the timed runners (ties
    share a place); last-3F is the cell's plus 0.1 s a place, shifted as the day's going and pace
    shift it; JRA runners carry odds and corner positions, NAR runners neither."""
    day = DAY0 + timedelta(days=index)
    jra = cell.jurisdiction == "jra"
    timed = sorted({t for i, t in enumerate(times) if t is not None and i not in scratched})
    is_heavy, is_slow = heavy(cell, index), slow(cell, index)
    km = (distance or cell.distance) / 1000
    number = race_no if race_no is not None else cell.race_no
    rid = f"{cell.jurisdiction}:{day.isoformat()}:{venue or cell.venue}:{number:02d}"
    rows = []
    for i, t in enumerate(times):
        out = i in scratched or t is None
        place = None if out else 1 + sum(1 for x in times if x is not None and x < t)
        l3f = None
        if jra and not out and cell.last3f is not None:
            l3f = cell.last3f + 0.1 * timed.index(t)
            if is_heavy:
                l3f += GOING * km
            if is_slow:
                l3f -= (1 - BETA) * PACE_DELTA
        rows.append(
            {
                "horse_id": f"9{cell.no:02d}{tag}{i:02d}{index:04d}",
                "race_id": rid,
                "race_date": day,
                "jurisdiction": cell.jurisdiction,
                "venue": venue or cell.venue,
                "race_no": number,
                "distance_m": distance or cell.distance,
                "surface": surface or cell.surface,
                "going": "HEAVY" if is_heavy else "GOOD",
                "race_class": "C1" if jra else None,
                "field_size": len(times) - len(scratched),
                "horse_no": i + 1,
                "is_scratched": i in scratched,
                "finish_pos": place,
                "lbw_lengths": None if out else 0.5 * (place - 1),
                "running_positions": [place, place] if jra and not out else None,
                "finish_time_s": None if out else t,
                "last_3f_s": l3f,
                "win_odds": 2.0 + (place or RUNNERS) if jra else None,
                "win_fav_rank": place if jra else None,
                "actual_wt_kg": 55.0,
                "avail_utc": known_from(day),
            }
        )
    return rows


def typical(cell: Cell, index: int, **kw) -> list[dict]:
    """The day's race of `cell` at its structure: the winner at `winner_time`, places 0.1 s/km
    apart."""
    t0 = winner_time(cell, index)
    return race_rows(cell, index, [t0 + k * SPREAD * cell.km for k in range(RUNNERS)], **kw)


def horse(cell_name: str, day: date, place: int = 0, tag: str = "0") -> str:
    """The horse id `race_rows` gives runner `place` of `cell_name`'s race on `day`."""
    return f"9{CELLS[cell_name].no:02d}{tag}{place:02d}{(day - DAY0).days:04d}"


# D3's extra races (tag "s"): (race_no, runner times in seconds), the per-km scale pinned in race
D3_SCALE = {
    "tok_t2000": (13, [122.0, 122.0, 120.0, 122.6, 123.0, 121.0]),
    "kyo_t1200": (13, [71.4, 70.2, 71.4 + 0.24, 72.0]),
    "nar44_d1200": (13, [76.8, 75.6, 77.4]),
    "tok_d1600": (15, [99.2, 97.6, 100.0, 99.2 + 0.16]),
}
NEW_CELL = Cell(11, "jra", "NII", 1, "turf", 1000, 57.0, 33.5)  # no race before D3


def all_rows() -> list[dict]:
    rows: list[dict] = []
    for index in range(HISTORY_DAYS + 3):  # the history, then D1, D2, D3
        for cell in CELLS.values():
            rows += typical(cell, index)
    d3 = HISTORY_DAYS + 2
    for name, (number, times) in D3_SCALE.items():
        rows += race_rows(CELLS[name], d3, list(times), race_no=number, tag="s")
    # a scratched and an untimed runner beside timed ones, in a cell with a par
    t2000 = CELLS["tok_t2000"]
    w = winner_time(t2000, d3)
    rows += race_rows(
        t2000, d3, [w, w + 0.2, None, w + 0.4, w + 0.6], race_no=14, scratched=frozenset({4}),
        tag="x",
    )  # fmt: skip
    # a cell with no earlier race: two races on its first day
    for number in (1, 2):
        rows += race_rows(NEW_CELL, d3, [57.0, 57.2, 57.4], race_no=number, tag=str(number))
    return rows


def frame(rows: list[dict]) -> pd.DataFrame:
    return table(rows, RUNS_SCHEMA).to_pandas()


def keyed(out: pd.DataFrame) -> dict[tuple[str, str], float]:
    keys = zip(out["race_id"].astype(str), out["horse_id"].astype(str), strict=True)
    return dict(zip(keys, out["figure"].astype(float), strict=True))


@pytest.fixture(scope="module")
def runs() -> pd.DataFrame:
    return frame(all_rows())


@pytest.fixture(scope="module")
def scored(runs: pd.DataFrame) -> pd.DataFrame:
    return sf.figures(runs)


@pytest.fixture(scope="module")
def fig(scored: pd.DataFrame) -> dict[tuple[str, str], float]:
    return keyed(scored)


def rid(cell: Cell, day: date, race_no: int | None = None, venue: str | None = None) -> str:
    number = race_no if race_no is not None else cell.race_no
    return f"{cell.jurisdiction}:{day.isoformat()}:{venue or cell.venue}:{number:02d}"


def winner_figure(fig: dict, name: str, day: date) -> float:
    cell = CELLS[name]
    return fig[(rid(cell, day), horse(name, day))]


# ---------------------------------------------------------------------------------------------
# The interface
# ---------------------------------------------------------------------------------------------


def test_figures_returns_one_row_per_run_in_input_order(runs: pd.DataFrame) -> None:
    shuffled = runs.sample(frac=1.0, random_state=1214).reset_index(drop=True)
    out = sf.figures(shuffled)
    assert len(out) == len(shuffled)
    for column in ("horse_id", "race_id", "race_date", "figure", "figure_avail_utc"):
        assert column in out.columns, column
    assert out["race_id"].astype(str).tolist() == shuffled["race_id"].astype(str).tolist()
    assert out["horse_id"].astype(str).tolist() == shuffled["horse_id"].astype(str).tolist()
    assert [pd.Timestamp(d).date() for d in out["race_date"]] == [
        pd.Timestamp(d).date() for d in shuffled["race_date"]
    ]
    assert pd.api.types.is_float_dtype(out["figure"])
    got = list(pd.to_datetime(out["figure_avail_utc"], utc=True))
    assert got == list(pd.to_datetime(shuffled["avail_utc"], utc=True))
    # most runs of the noise-free history have a figure, and a figure is a number, never filled
    assert out["figure"].notna().mean() > 0.5


def test_the_spec_is_plain_json_and_figures_default_to_it(
    runs: pd.DataFrame, scored: pd.DataFrame
) -> None:
    assert sf.FAMILY == "japan-speed-figure-v1"
    assert isinstance(sf.SPEC, dict) and sf.SPEC
    assert json.loads(json.dumps(sf.SPEC)) == sf.SPEC
    again = sf.figures(runs, spec=sf.SPEC)
    np.testing.assert_array_equal(again["figure"].to_numpy(), scored["figure"].to_numpy())


# ---------------------------------------------------------------------------------------------
# Availability: a day's figures are fixed by that day and the days before
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("last_day", [D1, D2], ids=["to-D1", "to-D2"])
def test_a_days_figures_never_depend_on_later_days(
    runs: pd.DataFrame, fig: dict, last_day: date
) -> None:
    upto = runs.loc[pd.to_datetime(runs["race_date"]).dt.date <= last_day].reset_index(drop=True)
    assert len(upto) < len(runs)
    part = keyed(sf.figures(upto))
    assert set(part) == {k for k in fig if date.fromisoformat(k[0].split(":")[1]) <= last_day}
    got = np.array([part[k] for k in sorted(part)])
    want = np.array([fig[k] for k in sorted(part)])
    np.testing.assert_array_equal(got, want)  # identical, NaN where NaN


def test_changing_a_later_run_changes_no_earlier_figure(runs: pd.DataFrame, fig: dict) -> None:
    changed = runs.copy()
    later = pd.to_datetime(changed["race_date"]).dt.date == D3
    changed.loc[later, "finish_time_s"] = changed.loc[later, "finish_time_s"] + 3.0
    changed.loc[later, "last_3f_s"] = changed.loc[later, "last_3f_s"] - 1.0
    after = keyed(sf.figures(changed))
    earlier = sorted(k for k in fig if date.fromisoformat(k[0].split(":")[1]) < D3)
    np.testing.assert_array_equal(
        np.array([after[k] for k in earlier]), np.array([fig[k] for k in earlier])
    )
    moved = [k for k in fig if k[0].split(":")[1] == D3.isoformat() and not math.isnan(fig[k])]
    assert moved and any(not math.isclose(after[k], fig[k]) for k in moved)


# ---------------------------------------------------------------------------------------------
# The scale, the par, going and pace
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(D3_SCALE))
def test_within_a_race_a_figure_is_seconds_per_km_faster(fig: dict, name: str) -> None:
    cell = CELLS[name]
    number, times = D3_SCALE[name]
    race = rid(cell, D3, race_no=number)
    figs = [fig[(race, horse(name, D3, i, tag="s"))] for i in range(len(times))]
    assert all(not math.isnan(f) for f in figs), figs
    for i, ti in enumerate(times):
        for j, tj in enumerate(times):
            if ti < tj:
                assert figs[i] > figs[j], (name, i, j, figs)
            if ti == tj:
                assert figs[i] == figs[j], (name, i, j, figs)
            # the difference is the time difference in seconds per 1000 m
            assert figs[i] - figs[j] == pytest.approx((tj - ti) / cell.km, abs=1e-6), (i, j)


def test_runs_at_their_cells_par_score_alike_across_course_distance_surface_and_venue(
    fig: dict,
) -> None:
    # D1 is a good, normal-pace day: each cell's race at the structure of its history
    winners = {name: winner_figure(fig, name, D1) for name in FLAT}
    assert all(not math.isnan(v) for v in winners.values()), winners
    centre = float(np.median(list(winners.values())))
    for name, value in winners.items():
        assert value == pytest.approx(centre, abs=TOL), (name, winners)
    # the brief's example: 1200 m around 70 s and 2000 m around 122 s, both at par
    assert winners["tok_t1200"] == pytest.approx(winners["tok_t2000"], abs=TOL)
    # each place behind is 0.1 s/km slower: the second runner scores 0.1 lower
    for name in FLAT:
        cell = CELLS[name]
        second = fig[(rid(cell, D1), horse(name, D1, 1))]
        assert winners[name] - second == pytest.approx(SPREAD, abs=1e-6), name


@pytest.mark.parametrize("name", TURF)
def test_the_going_adjustment_levels_heavy_and_good_typical_runs(fig: dict, name: str) -> None:
    # D2 is HEAVY on turf (odd day): its typical winner is 1.5 s/km slower than D1's (GOOD)
    cell = CELLS[name]
    assert winner_time(cell, HISTORY_DAYS + 1) - winner_time(cell, HISTORY_DAYS) == pytest.approx(
        GOING * cell.km
    )
    good, wet = winner_figure(fig, name, D1), winner_figure(fig, name, D2)
    assert not math.isnan(good) and not math.isnan(wet)
    assert wet == pytest.approx(good, abs=TOL), (name, good, wet)


def test_the_pace_adjustment_levels_a_slow_early_race(fig: dict) -> None:
    # D2's KYO dirt 1800 race is slow early (3.6 s) and finishes 1.8 s (1 s/km) slower
    normal = winner_figure(fig, "kyo_d1800", D1)
    slow_early = winner_figure(fig, "kyo_d1800", D2)
    assert not math.isnan(normal) and not math.isnan(slow_early)
    assert slow_early == pytest.approx(normal, abs=TOL), (normal, slow_early)
    # NAR runs publish no last 3F: no pace term, still a figure (at par: about as D1's)
    for day in (D1, D2):
        nar = winner_figure(fig, "nar44_d1200", day)
        assert not math.isnan(nar)
        assert nar == pytest.approx(normal, abs=TOL), (day, nar, normal)


def test_the_par_weights_recent_races_more(fig: dict) -> None:
    # NAR venue 45, 1400 m ran at 65.0 s/km for 60 days, then 64.0 s/km for 60 days; its 1200 m
    # stayed at 66.0. Both D1 races are at their recent structure. With every earlier race
    # weighted alike the 1400 m par sits halfway, 0.5 s/km above its recent time; an exponential
    # decay weights the recent races more, so the gap is above 0 and below 0.5.
    gap = winner_figure(fig, "nar45_d1400", D1) - winner_figure(fig, "nar45_d1200", D1)
    assert 0.0 < gap < 0.499, gap


# ---------------------------------------------------------------------------------------------
# No figure
# ---------------------------------------------------------------------------------------------


def test_runs_without_a_par_or_a_time_have_no_figure(fig: dict) -> None:
    # a cell's first day: no earlier race, so no par, though its other race of the day finished
    for number in (1, 2):
        race = rid(NEW_CELL, D3, race_no=number)
        for i in range(3):
            assert math.isnan(
                fig[(race, f"9{NEW_CELL.no:02d}{number}{i:02d}{HISTORY_DAYS + 2:04d}")]
            )
    # scratched (4) and untimed (2) runners have none; their race's timed runners have one
    race = rid(CELLS["tok_t2000"], D3, race_no=14)
    figs = [fig[(race, horse("tok_t2000", D3, i, tag="x"))] for i in range(5)]
    assert math.isnan(figs[2]) and math.isnan(figs[4]), figs
    assert all(not math.isnan(figs[i]) for i in (0, 1, 3)), figs
    # a jump race has none, though its cell has a full history
    for day in (D1, D2, D3):
        for place in range(RUNNERS):
            assert math.isnan(fig[(rid(CELLS["tok_j3000"], day), horse("tok_j3000", day, place))])
